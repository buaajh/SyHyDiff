"""Request another signal proposal only when a local service window needs revision."""

import json
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import combinations
from math import ceil
from time import perf_counter_ns
from unittest.mock import patch

import torch

from .controller import Decision, encode, project_plan


@dataclass(frozen=True)
class Plan:
    phases: tuple
    green: tuple


def window(plan, movement):
    horizon = len(plan.green)
    start = next((h for h, row in enumerate(plan.green) if row[movement]), horizon)
    end = next((h for h in range(start, horizon) if not plan.green[h][movement]), horizon)
    return start, end


def entry_bounds(car, cfg, *, local_gap):
    """Optimistic and latest unavoidable entry bins under the car's motion limits."""
    first = last = cfg.horizon
    fast = slow = car.speed
    fast_dist = slow_dist = 0.0
    for h in range(cfg.horizon):
        fast_next = min(cfg.max_speed, fast + cfg.max_acceleration * cfg.dt)
        if local_gap and h < 2 and car.leader_gap < 8.0:
            cap = max(0.0, (car.leader_gap - 2.0) / 1.5)
            fast_next = max(0.0, fast + cfg.min_acceleration * cfg.dt, min(fast_next, cap))
        slow_next = max(0.0, slow + cfg.min_acceleration * cfg.dt)
        fast_dist += (fast + fast_next) * 0.5 * cfg.dt
        slow_dist += (slow + slow_next) * 0.5 * cfg.dt
        if first == cfg.horizon and fast_dist >= car.distance:
            first = h
        if last == cfg.horizon and slow_dist >= car.distance:
            last = h
        fast, slow = fast_next, slow_next
    return first, last


def conflict_pairs(junction, vehicles, arrivals, cfg):
    """Only count conflicting movements likely to need the same service interval."""
    clearance = junction.yellow + junction.all_red
    urgent = set()
    for a, b in combinations(vehicles, 2):
        lo, hi = sorted((arrivals[a.id], arrivals[b.id]))
        if hi >= cfg.horizon or hi - lo >= cfg.signal_stride + clearance:
            continue
        if not any(p[a.movement] in "Gg" and p[b.movement] in "Gg" for p in junction.greens):
            urgent.update((a.id, b.id))
    return urgent


def revisions(junction, vehicles, plan, cfg, conflicts):
    requests = {}
    next_activation = cfg.signal_stride + junction.yellow + junction.all_red
    for car in vehicles:
        first, last = entry_bounds(car, cfg, local_gap=True)
        start, end = window(plan, car.movement)
        usable = max(start, first) <= min(end - 1, last)
        # If a car can wait until the next decision, an extra exchange now has
        # little actionable value. Conflicting nearby requests warrant a report.
        if first < cfg.horizon and (car.id in conflicts or (not usable and first < next_activation)):
            requests[car.id] = (first, last)
    return requests


def road_score(junction, vehicles, plan, arrivals, latest):
    """Road-side predicted service delay; all inputs are observed or reported."""
    horizon = len(plan.green)
    clearance = junction.yellow + junction.all_red
    cost = 0.025 * sum(q for row in plan.green for q, allowed in zip(junction.queues, row) if not allowed)
    for car in vehicles:
        earliest = arrivals[car.id]
        # Estimate stopped vehicles ahead using only distance and approach queue.
        ahead = min(junction.queues[car.movement], int(car.distance / 7.5))
        served = 0.0
        use = None
        for h, row in enumerate(plan.green):
            if row[car.movement]:
                if earliest <= h <= latest[car.id] and served >= ahead:
                    use = h
                    break
                served += 0.5
        if use is None:
            # Receding-horizon continuation: still-red approaches must clear;
            # include the unserved front of the queue instead of a flat penalty.
            extra = 0 if plan.green[-1][car.movement] else clearance
            use = max(earliest, horizon + extra + 2.0 * max(0.0, ahead - served))
        cost += (1.4 if car.priority == "H" else 1.0) * (use - earliest)
    for prior in junction.priors:
        h = int(prior.eta)
        if h < horizon:
            cost += (3.0 if prior.priority == "H" else 2.0) * (1.0 - plan.green[h][prior.movement])
    return cost


def service_plan(junction, vehicles, arrivals, cfg):
    """One queue-aware feasible alternative; native projection has final authority."""
    slots = ceil(cfg.horizon / cfg.signal_stride)
    requests = [
        (arrivals[v.id] - min(10.0, 2.0 * junction.queues[v.movement]), v.movement, v.priority)
        for v in vehicles
    ]
    if not requests:
        requests = [(v.eta, v.movement, v.priority) for v in junction.priors]
    phase = junction.current
    sequence = []
    for slot in range(slots):
        start = slot * cfg.signal_stride

        def rank(phase_id):
            allowed = junction.greens[phase_id]
            ready = start + (0 if phase_id == phase else junction.yellow + junction.all_red)
            # Demand for the next stride remains relevant across a signal change.
            due = [
                priority
                for at, movement, priority in requests
                if at < ready + cfg.signal_stride and allowed[movement] in "Gg"
            ]
            return (
                sum(p == "H" for p in due),
                len(due),
                sum(q for q, lamp in zip(junction.queues, allowed) if lamp in "Gg"),
                phase_id == phase,
            )

        phase = max(range(len(junction.greens)), key=rank)
        sequence.append(phase)
    return projected(junction, sequence, cfg)


def projected(junction, phases, cfg):
    native, green = project_plan(junction, phases, cfg.horizon, cfg.signal_stride)
    return Plan(tuple(native), tuple(map(tuple, green)))


def choose_signal(
    controller, junction, vehicles, batch, masks, context, report, arrivals, latest, previous
):
    model, cfg = controller.model, controller.model.config
    pm, mm, _ = masks
    tokens = model._road_tokens(batch, context, report, mm)
    proposals = [previous] if previous is not None else []
    if len(proposals) < controller.samples:
        proposals.append(service_plan(junction, vehicles, arrivals, cfg))

    def projector(p):
        plan = projected(junction, p[0].tolist(), cfg)
        return p.new_tensor([plan.phases]), context.new_tensor([plan.green])

    while len(proposals) < controller.samples:
        phase = model.signal.sample(
            tokens, pm, mm, batch["phase_movements"], controller.generator, projector, cfg.project_each_step
        )
        proposals.append(projected(junction, phase[0].tolist(), cfg))
    return min(proposals, key=lambda p: road_score(junction, vehicles, p, arrivals, latest))


def choose_car_actions(controller, vehicles, batch, masks, plan):
    from .extended_intents import _car_score

    model, cfg = controller.model, controller.model.config
    _, mm, vm = masks
    permission = batch["movement_features"].new_tensor([plan.green])
    decoded, tokens = model._car_input(permission, mm)
    best = {}
    for _ in range(controller.samples):
        raw, adjusted, _, _ = model._sample_car(
            batch,
            tokens,
            decoded,
            mm,
            vm,
            controller.guidance_scale,
            controller.generator,
            controller.project_vehicle,
        )
        for i, car in enumerate(vehicles):
            start, end = window(plan, car.movement)
            message = (start < end, start / cfg.horizon, end / cfg.horizon)
            actions = tuple(adjusted["accelerations"][0, i].tolist())
            score = _car_score(car, actions, message)
            if car.id not in best or score < best[car.id][0]:
                best[car.id] = (
                    score,
                    actions,
                    tuple(raw[0, i].tolist()),
                    bool(adjusted["unavoidable"][0, i]),
                )
    return best


@torch.no_grad()
def decide(controller, junction):
    start = perf_counter_ns()
    model, cfg = controller.model, controller.model.config
    batch, vehicles = encode(junction, cfg)
    batch = model._input(batch)
    masks = model._masks(batch)
    permission, _ = model._initial(batch, masks[0])
    report = model._initial_report(batch)
    # Only the telemetry fields distance/speed are disclosed before a window
    # is sent. Immediate leader gap is used locally unless a report is needed.
    bounds = {v.id: entry_bounds(v, cfg, local_gap=False) for v in vehicles}
    first = {i: value[0] for i, value in bounds.items()}
    last = {i: value[1] for i, value in bounds.items()}
    first_plan = choose_signal(
        controller, junction, vehicles, batch, masks, permission, report, first, last, None
    )
    serving = first_plan
    conflicts = conflict_pairs(junction, vehicles, first, cfg)
    before_local_check = perf_counter_ns()
    # The initial window includes a request bit when the RSU observes competing movements.
    requests = revisions(junction, vehicles, first_plan, cfg, conflicts)
    feasibility_ns = perf_counter_ns() - before_local_check if vehicles else 0
    if requests:
        report = report.clone()
        for i, car in enumerate(vehicles):
            if car.id in requests:
                first[car.id], last[car.id] = requests[car.id]
                # Network was trained on (validity, normalized entry bin);
                # the upper bound is used separately by the physical scorer.
                report[0, i, 0], report[0, i, 1] = 1.0, first[car.id] / cfg.horizon
        context = permission.new_tensor([first_plan.green])
        serving = choose_signal(
            controller, junction, vehicles, batch, masks, context, report, first, last, first_plan
        )
    signal_end = perf_counter_ns()
    changes = sum(window(serving, v.movement) != window(first_plan, v.movement) for v in vehicles)
    choices = choose_car_actions(controller, vehicles, batch, masks, serving) if vehicles else {}
    end = perf_counter_ns()
    controller.adaptive_rows.append(
        dict(
            now=junction.now,
            tls=junction.id,
            vehicles=len(vehicles),
            conflict_vehicles=len(conflicts),
            reports=len(requests),
            rounds=1 + bool(requests),
            window_updates=changes,
            initial_uploads=len(vehicles),
            initial_windows=len(vehicles),
            signal_ns=signal_end - start - feasibility_ns,
            vehicle_ns=end - signal_end + feasibility_ns if vehicles else 0,
            joint_ns=end - start,
            revised_phase=first_plan.phases[0] != serving.phases[0],
        )
    )
    return Decision(
        serving.phases[0],
        {i: c[1] for i, c in choices.items()},
        serving.phases,
        serving.green,
        {i: c[2] for i, c in choices.items()},
        tuple(i for i, c in choices.items() if c[3]),
    )


@contextmanager
def install(dest):
    """Use on-demand coordination for mission requests and record decision times."""
    from . import controller

    rows = []

    def registered(instance, obs):
        instance.adaptive_rows = rows
        return decide(instance, obs)

    with patch.object(controller.JointController, "decide", registered):
        yield
    counts = {
        key: sum(row[key] for row in rows)
        for key in (
            "vehicles",
            "reports",
            "window_updates",
            "initial_uploads",
            "initial_windows",
            "revised_phase",
        )
    }
    counts.update(decisions=len(rows), revisions=sum(row["rounds"] == 2 for row in rows))
    counts["radio_packets"] = sum(
        counts[k] for k in ("initial_uploads", "initial_windows", "reports", "window_updates")
    )
    target = dest / "adaptive_audit.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(
        json.dumps(dict(schema=1, counts=counts, rows=rows), allow_nan=False),
        encoding="utf-8",
    )
    temp.replace(target)
