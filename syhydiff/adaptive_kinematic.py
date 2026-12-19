"""Apply native SUMO semi-implicit motion and observed approach limits to adaptive SyHyDiff."""

from contextlib import ExitStack, contextmanager
from functools import partial
from math import ceil, isfinite
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import adaptive_policy as adaptive


def lane_limit(ident):
    import traci

    return traci.vehicle.getAllowedSpeed(ident)


def bounded(speed, action, limit, cfg):
    return min(
        limit, max(0.0, speed + max(cfg.min_acceleration, min(cfg.max_acceleration, action)) * cfg.dt)
    )


def entry_bounds(car, cfg, *, local_gap, limits):
    cap = limits[car.id]
    first = last = cfg.horizon
    fast = slow = car.speed
    upper = lower = 0.0
    for h in range(cfg.horizon):
        target = fast + cfg.max_acceleration * cfg.dt
        if local_gap and h < 2 and car.leader_gap < 8.0:
            target = min(target, max(0.0, (car.leader_gap - 2.0) / 1.5))
        fast = bounded(fast, (target - fast) / cfg.dt, cap, cfg)
        slow = bounded(slow, cfg.min_acceleration, cap, cfg)
        upper += fast * cfg.dt
        lower += slow * cfg.dt
        if upper >= car.distance and first == cfg.horizon:
            first = h
        if lower >= car.distance and last == cfg.horizon:
            last = h
    return first, last


def trace(actions, speed, distance, cap, cfg):
    entry, cross_speed = None, 0.0
    for h, a in enumerate(actions):
        after = bounded(speed, a, cap, cfg)
        distance -= after * cfg.dt
        speed = after
        if entry is None and distance <= 0.0:
            entry, cross_speed = h, speed
    return entry, cross_speed, distance, speed


def car_cost(car, actions, message, *, cfg, limits):
    cap = limits[car.id]
    enter, cross_speed, distance, speed = trace(actions, car.speed, car.distance, cap, cfg)
    horizon = len(actions)
    if enter is not None:
        legal = message[0] and round(message[1] * horizon) <= enter < round(message[2] * horizon)
        return int(not legal), enter + 1 + (cap - cross_speed) / 4.0
    return 0, horizon + distance / 6.0 + (cap - speed) / 3.0


def entry_profile(model, actions, batch, return_per_vehicle=False):
    c = model.config
    speed = batch["initial_speed"].to(actions)
    cap = batch["approach_cap"].to(actions)
    pos = torch.zeros_like(speed)
    dist = batch["distance_to_stop"].to(actions)
    before = torch.sigmoid(-dist / c.entry_temperature)
    masses = []
    for action in actions.unbind(-1):
        speed = torch.minimum(
            cap, (speed + action.clamp(c.min_acceleration, c.max_acceleration) * c.dt).clamp_min(0.0)
        )
        pos = pos + speed * c.dt
        after = torch.sigmoid((pos - dist) / c.entry_temperature)
        masses.append((after - before).clamp_min(0.0))
        before = after
    index = batch["movement_index"]
    count = batch["movement_features"].shape[2]
    native = index.clamp(0, count - 1)
    valid = (
        (index >= 0) & (index < count) & batch["vehicle_mask"] & batch["movement_mask"].gather(1, native)
    )
    one = F.one_hot(native, count).to(actions) * valid[..., None]
    per_car = torch.stack(masses, -1)[..., None] * one[:, :, None]
    aggregate = per_car.sum(1)
    return (aggregate, per_car) if return_per_vehicle else aggregate


def stopping_distance(speed, cfg):
    """Sum post-braking speeds until rest; works on scalars or tensors."""
    dv = -cfg.min_acceleration * cfg.dt
    n = (
        (torch.ceil(speed / dv) - 1).clamp_min(0.0)
        if torch.is_tensor(speed)
        else max(0, ceil(speed / dv) - 1)
    )
    return (n * speed - 0.5 * dv * n * (n + 1)) * cfg.dt


def window_reference(branch, batch, green):
    c = branch.config
    if not c.vehicle_residual_scale:
        return None
    cap = batch["approach_cap"]
    speed = batch["initial_speed"]
    rem = batch["distance_to_stop"]
    index = batch["movement_index"].clamp(0, green.shape[-1] - 1)
    own = green.transpose(1, 2).gather(1, index[..., None].expand(-1, -1, c.horizon)) > 0.5
    gap = batch["vehicle_features"][:, :, 2] * 100.0

    def step(v, target, h):
        if h < 2:
            target = torch.where(
                gap < 8.0, torch.minimum(target, ((gap - 2.0) / 1.5).clamp_min(0.0)), target
            )
        a = ((target - v) / c.dt).clamp(c.min_acceleration, c.max_acceleration)
        return torch.minimum(cap, (v + a * c.dt).clamp_min(0.0))

    fast, pos = speed, torch.zeros_like(rem)
    reachable = []
    for h in range(c.horizon):
        fast = step(fast, fast + c.max_acceleration * c.dt, h)
        pos = pos + fast * c.dt
        reachable.append(pos >= rem)
    reach = torch.stack(reachable, -1)
    bins = torch.arange(c.horizon, device=speed.device)[None, None]
    first = torch.where(reach, bins, c.horizon).amin(-1)
    target = torch.where(reach & own, bins, c.horizon).amin(-1)
    result = []
    for h in range(c.horizon):
        n = (target - h + 0.5).clamp_min(0.5)
        # Under the post-speed update, constant a travels n*v*dt+n(n+1)*a*dt²/2.
        intercept = 2.0 * (rem - speed * n * c.dt) / (n * (n + 1.0) * c.dt * c.dt)
        cruise = (
            speed + torch.where((target == first) | (h >= target), c.max_acceleration, intercept) * c.dt
        )
        # Fastest speed whose one-step advance and discrete full-braking tail fit.
        # Each segment of the discrete stopping-distance curve is linear:
        # for N=ceil(v/(b*dt)), v*dt+stop(v)=N*v*dt-b*dt²*N(N-1)/2.
        safe_dist = (rem - 1.0).clamp_min(0.0)
        b = -c.min_acceleration
        n_stop = ((1 + 8 * safe_dist / (b * c.dt * c.dt)).sqrt() * 0.5 + 0.5).floor().clamp_min(1.0)
        stop = (safe_dist + 0.5 * b * c.dt * c.dt * n_stop * (n_stop - 1.0)) / (n_stop * c.dt)
        proposed = torch.where(target < c.horizon, cruise, stop)
        after = step(speed, torch.where(rem <= 0.0, speed + c.max_acceleration * c.dt, proposed), h)
        result.append((after - speed) / c.dt)
        rem = rem - after * c.dt
        speed = after
    return branch.normalize(torch.stack(result, -1))


def repair_one(actions, speed, distance, limit, allowed, cfg):
    """Search bounded acceleration offsets for a feasible crossing."""
    width = cfg.max_acceleration - cfg.min_acceleration
    margin = 1.0e-4

    def rollout(offset):
        pos, v = 0.0, speed
        positions = []
        for a in actions:
            v = bounded(v, a + offset, limit, cfg)
            pos += v * cfg.dt
            positions.append(pos)
        return positions, pos + stopping_distance(v, cfg)

    def classify(offset):
        positions, stop = rollout(offset)
        entered = next((h for h, x in enumerate(positions) if x >= distance), None)
        return allowed[entered] if entered is not None else stop <= distance - margin

    def boundary(condition):
        lo, hi = -width, width
        for _ in range(33):
            mid = (lo + hi) * 0.5
            if condition(mid):
                hi = mid
            else:
                lo = mid
        return hi, lo

    if distance <= 0.0 or classify(0.0):
        return actions, 0, 0.0
    low, stop_min = rollout(-width)
    high, stop_max = rollout(width)
    best = None
    for h, on in enumerate(allowed):
        if not on or high[h] < distance + margin or (h and low[h - 1] > distance - margin):
            continue
        lo = (
            -width
            if low[h] >= distance + margin
            else boundary(lambda delta: rollout(delta)[0][h] >= distance + margin)[0]
        )
        hi = (
            width
            if not h or high[h - 1] <= distance - margin
            else boundary(lambda delta: rollout(delta)[0][h - 1] > distance - margin)[1]
        )
        if lo <= hi:
            candidate = min(hi, max(lo, 0.0))
            if (best is None or abs(candidate) < abs(best)) and classify(candidate):
                best = candidate
    if best is not None:
        delta, status = best, 1
    elif stop_min <= distance - margin:
        hi = (
            width
            if stop_max <= distance - margin
            else boundary(lambda off: rollout(off)[1] > distance - margin)[1]
        )
        delta, status = min(0.0, hi), 2
    else:
        delta, status = -width, 3
    corrected = [max(cfg.min_acceleration, min(cfg.max_acceleration, a + delta)) for a in actions]
    return corrected, status, delta


def project_vehicle_actions(model, actions, green, batch):
    output = actions.clone()
    status = torch.zeros_like(batch["vehicle_mask"], dtype=torch.long)
    offsets = torch.zeros_like(batch["initial_speed"])
    for b, i in batch["vehicle_mask"].nonzero().tolist():
        movement = int(batch["movement_index"][b, i])
        allowed = (green[b, :, movement] > 0.5).tolist()
        new, flag, correction = repair_one(
            actions[b, i].tolist(),
            float(batch["initial_speed"][b, i]),
            float(batch["distance_to_stop"][b, i]),
            float(batch["approach_cap"][b, i]),
            allowed,
            model.config,
        )
        if flag:
            output[b, i] = actions.new_tensor(new)
            status[b, i], offsets[b, i] = flag, correction
    return dict(
        accelerations=output,
        unavoidable=(status == 3),
        vehicle_projection_status=status,
        vehicle_projection_offset=offsets,
    )


@contextmanager
def install(dest, *, speed_reader=lane_limit):
    original_encode, base_decide = adaptive.encode, adaptive.decide
    limits = {}
    with adaptive.install(dest), ExitStack() as hooks:
        from . import extended_intents

        def encode(obs, cfg):
            batch, cars = original_encode(obs, cfg)
            cap = torch.full_like(batch["initial_speed"], cfg.max_speed)
            limits.clear()
            for i, car in enumerate(cars):
                permitted = float(speed_reader(car.id))
                if not isfinite(permitted) or permitted < 0.0:
                    raise ValueError(f"Invalid current allowed speed for {car.id}: {permitted}")
                limits[car.id] = min(cfg.max_speed, permitted)
                cap[0, i] = limits[car.id]
            batch["approach_cap"] = cap
            return batch, cars

        def decide(instance, obs):
            cfg = instance.model.config
            with patch.object(extended_intents, "_car_score", partial(car_cost, cfg=cfg, limits=limits)):
                return base_decide(instance, obs)

        hooks.enter_context(patch.object(adaptive, "encode", encode))
        hooks.enter_context(patch.object(adaptive, "entry_bounds", partial(entry_bounds, limits=limits)))
        hooks.enter_context(patch.object(adaptive, "decide", decide))
        yield
