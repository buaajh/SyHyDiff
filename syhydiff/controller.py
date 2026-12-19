"""Bridge between native SUMO movement indices and short joint plans."""

from dataclasses import dataclass
from math import isfinite

import torch

from .models import ModelConfig


@dataclass(frozen=True)
class VehicleInput:
    id: str
    movement: int
    distance: float
    speed: float
    priority: str
    kind: str
    stage: str
    eta: float
    route_version: int = 1
    message_age: float = 0.0
    leader_gap: float = 100.0
    age: float = 0.0

    @property
    def eligible(self):
        return self.stage == "outbound" or (self.stage == "return" and self.kind == "round")


@dataclass(frozen=True)
class CloudPrior:
    movement: int
    priority: str
    kind: str
    stage: str
    eta: float


@dataclass(frozen=True)
class JunctionInput:
    id: str
    now: float
    greens: tuple[str, ...]
    current: int
    green_age: int
    queues: tuple[float, ...]
    vehicles: tuple[VehicleInput, ...]
    min_green: int = 5
    max_green: int = 60
    yellow: int = 3
    all_red: int = 1
    priors: tuple[CloudPrior, ...] = ()

    def validate(self):
        if not self.greens or not (0 <= self.current < len(self.greens)):
            raise ValueError("Expected a native current green phase")
        if len(self.queues) < 1 or any(len(g) != len(self.queues) for g in self.greens):
            raise ValueError("Phase states and queues must use the same native SUMO linkIndex")
        if not (
            0 < self.min_green <= self.max_green
            and self.green_age >= 0
            and self.yellow >= 0
            and self.all_red >= 0
        ):
            raise ValueError("Invalid signal timing")
        if len(set(v.id for v in self.vehicles)) != len(self.vehicles):
            raise ValueError("Vehicle IDs must be unique within an observation")
        for v in self.vehicles:
            if (
                v.movement not in range(len(self.queues))
                or v.priority not in ("H", "L")
                or v.kind not in ("single", "round")
                or not all(isfinite(a) and a >= 0 for a in (v.distance, v.speed, v.eta, v.message_age))
            ):
                raise ValueError(f"Invalid request from {v.id}")


def encode(obs: JunctionInput, cfg: ModelConfig):
    obs.validate()
    if len(obs.greens) > cfg.num_phases:
        raise ValueError(f"{obs.id} needs {len(obs.greens)} phases, model capacity is {cfg.num_phases}")
    if cfg.movement_features != 8 or cfg.vehicle_features != 10 or cfg.dt != 1.0:
        raise ValueError("This SUMO encoder uses a 1s clock and the 8/10 feature schema")
    vehicles = [v for v in obs.vehicles if v.eligible]
    n = len(obs.queues)
    count = max(1, len(vehicles))
    service = torch.zeros(cfg.num_phases, n)
    for p, g in enumerate(obs.greens):
        service[p] = torch.tensor([c in "gG" for c in g])
    times = torch.arange(cfg.horizon).float()
    feat = torch.zeros(cfg.horizon, n, 8)
    feat[:, :, 0] = torch.tensor(obs.queues).clamp(0, 60) / 30
    feat[:, :, 1] = service[obs.current]
    feat[:, :, 2] = min(2.0, obs.green_age / obs.max_green)
    feat[:, :, 3] = times[:, None] / cfg.horizon
    vf = torch.zeros(count, 10)
    index = torch.zeros(count, dtype=torch.long)
    distances, speeds = torch.full((count,), 100.0), torch.zeros(count)
    for v in [*vehicles, *obs.priors]:
        if not (0 <= v.movement < n and isfinite(v.eta) and v.eta >= 0):
            raise ValueError("Invalid movement/time in cloud anchor")
        demand = (1 - (times - v.eta).abs() / cfg.signal_stride).clamp_min(0)
        feat[:, v.movement, 4 if v.priority == "H" else 5] += demand
        feat[:, v.movement, 6] += float(v.kind == "round") * demand
        feat[:, v.movement, 7] += float(v.stage == "return") * demand
    for j, v in enumerate(vehicles):
        index[j], distances[j], speeds[j] = v.movement, v.distance, v.speed
        vf[j] = torch.tensor(
            [
                v.distance / 100,
                v.speed / cfg.max_speed,
                min(v.leader_gap, 100) / 100,
                v.priority == "H",
                v.kind == "round",
                v.stage == "return",
                v.eta / cfg.horizon,
                v.message_age / cfg.horizon,
                v.age / 300,
                obs.queues[v.movement] / 30,
            ]
        )
    batch = dict(
        movement_features=feat.clamp(-4, 4),
        vehicle_features=vf.clamp(-4, 4),
        phase_movements=service,
        movement_index=index,
        distance_to_stop=distances,
        initial_permission=service[obs.current].expand(cfg.horizon, -1).clone(),
        initial_speed=speeds,
        phase_mask=torch.arange(cfg.num_phases) < len(obs.greens),
        movement_mask=torch.ones(n, dtype=torch.bool),
        vehicle_mask=torch.arange(count) < len(vehicles),
    )
    return {k: value.unsqueeze(0) for k, value in batch.items()}, vehicles


def project_plan(obs: JunctionInput, proposals, horizon, stride):
    """Execute the signal timing automaton on a planning clock, starting at a green.

    During clearance both the outgoing and incoming movements have no new planned
    entries. The SUMO runner can hold all-red longer when internal lanes are occupied.
    """
    p = obs.current
    age = obs.green_age
    pending = None
    clear = 0
    result, permissions = [], []
    for h in range(horizon):
        if pending is not None and clear == 0:
            p, pending, age = pending, None, 0
        if h % stride == 0:
            wish = int(proposals[h // stride])
            if pending is None and age >= obs.min_green:
                allowed = list(range(len(obs.greens)))
                if age + min(stride, horizon - h) > obs.max_green and len(allowed) > 1:
                    allowed.remove(p)
                # Local class precedence applies only to currently serviceable
                # movements within this decision interval. Clearance costs time.
                scores = {}
                for candidate in allowed:
                    lo = h + (0 if candidate == p else obs.yellow + obs.all_red)
                    hi = h + stride
                    ranks = [
                        2 if v.priority == "H" else 1
                        for v in obs.vehicles
                        if v.eligible
                        and obs.greens[candidate][v.movement] in "Gg"
                        and lo < hi
                        and max(h, v.eta) < hi
                        and (h == 0 or v.eta >= h - stride)
                    ]
                    scores[candidate] = max(ranks, default=0)
                best = max(scores.values())
                choices = [c for c in allowed if scores[c] == best]
                selected = wish if wish in choices else (p if p in choices else choices[0])
                if selected != p:
                    pending = selected
                    clear = obs.yellow + obs.all_red
            result.append(pending if pending is not None else p)
        if pending is not None and clear == 0:
            p, pending, age = pending, None, 0
        if pending is None:
            permissions.append([float(c in "Gg") for c in obs.greens[p]])
            age += 1
        else:
            permissions.append([0.0] * len(obs.queues))
            clear -= 1
    return result, permissions


@dataclass
class Decision:
    phase: int
    accelerations: dict[str, tuple[float, ...]]
    phases: tuple[int, ...]
    permission: tuple[tuple[float, ...], ...]
    raw_accelerations: dict[str, tuple[float, ...]] | None = None
    unavoidable: tuple[str, ...] = ()


def _entry_counts(junction, trajectories, permission, dt):
    totals = dict(
        planned_entries=0, planned_outside_window=0, eligible_vehicles=0, no_crossing_in_horizon=0
    )
    for vehicle in junction.vehicles:
        if not vehicle.eligible:
            continue
        totals["eligible_vehicles"] += 1
        distance, speed = vehicle.distance, vehicle.speed
        for h, a in enumerate(trajectories[vehicle.id]):
            next_speed = min(12.0, max(0.0, speed + dt * a))
            distance -= (speed + next_speed) * 0.5 * dt
            speed = next_speed
            if distance <= 0.0:
                totals["planned_entries"] += 1
                totals["planned_outside_window"] += int(not permission[h][vehicle.movement])
                break
        else:
            totals["no_crossing_in_horizon"] += 1
    return totals


def plan_diagnostics(junction: JunctionInput, decision: Decision, dt: float = 1.0):
    """Compare hard first entries before/after vehicle projection in the same signal window."""
    totals = _entry_counts(junction, decision.accelerations, decision.permission, dt)
    if decision.raw_accelerations is not None:
        raw_totals = _entry_counts(junction, decision.raw_accelerations, decision.permission, dt)
        totals["raw_planned_entries"] = raw_totals["planned_entries"]
        totals["raw_planned_outside_window"] = raw_totals["planned_outside_window"]
        totals["vehicle_plans_adjusted"] = sum(
            path != decision.raw_accelerations[ident] for ident, path in decision.accelerations.items()
        )
        totals["unavoidable_plans"] = len(decision.unavoidable)
    return totals


def plan_cost(junction, decision):
    """Rank complete joint samples by violation count, then expected approach and queue cost."""
    violations = 0
    cost = 0.0
    for v in junction.vehicles:
        if not v.eligible:
            continue
        remaining, speed = v.distance, v.speed
        for h, accel in enumerate(decision.accelerations[v.id]):
            next_speed = min(12.0, max(0.0, speed + accel))
            remaining -= (speed + next_speed) * 0.5
            speed = next_speed
            if remaining <= 0:
                violations += int(not decision.permission[h][v.movement])
                delay = h + 1 + (12.0 - speed) / 4.0
                break
        else:
            delay = len(decision.permission) + remaining / 6.0 + (12.0 - speed) / 3.0
        cost += delay * (1.4 if v.priority == "H" else 1.0)
    for anchor in junction.priors:
        h = int(anchor.eta)
        if 0 <= h < len(decision.permission):
            cost += (3.0 if anchor.priority == "H" else 2.0) * (
                1.0 - decision.permission[h][anchor.movement]
            )
    cost += 0.025 * sum(
        sum(q * (1.0 - g) for q, g in zip(junction.queues, row)) for row in decision.permission
    )
    return violations, cost


class JointController:
    def __init__(self, model, rounds=2, guidance_scale=0.0, seed=1, project_vehicle=True, samples=1):
        self.model = model.eval()
        self.rounds = rounds
        self.guidance_scale = guidance_scale
        self.project_vehicle = project_vehicle
        if samples < 1:
            raise ValueError("Expected at least one joint sample")
        self.samples = samples
        self.generator = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)

    def decide(self, junction):
        cfg = self.model.config
        batch, vehicles = encode(junction, cfg)
        device = next(self.model.parameters()).device
        batch = {k: v.to(device) for k, v in batch.items()}

        def projector(phases):
            chosen, permission = project_plan(junction, phases[0].tolist(), cfg.horizon, cfg.signal_stride)
            return phases.new_tensor([chosen]), torch.tensor(
                [permission], device=device, dtype=torch.float32
            )

        candidates = [self._sample(batch, vehicles, projector) for _ in range(self.samples)]
        if self.samples == 1:
            return candidates[0]
        return min(candidates, key=lambda candidate: plan_cost(junction, candidate))

    def _sample(self, batch, vehicles, projector):
        out = self.model.sample(
            batch,
            rounds=self.rounds,
            guidance_scale=self.guidance_scale,
            project_vehicle=self.project_vehicle,
            phase_projector=projector,
            generator=self.generator,
        )
        phases = tuple(out["phases"][0].tolist())
        actions = out["accelerations"][0].detach().cpu().tolist()
        raw = out["raw_accelerations"][0].detach().cpu().tolist()
        return Decision(
            phases[0],
            {v.id: tuple(actions[i]) for i, v in enumerate(vehicles)},
            phases,
            tuple(map(tuple, out["permission"][0].detach().cpu().tolist())),
            {v.id: tuple(raw[i]) for i, v in enumerate(vehicles)},
            tuple(v.id for i, v in enumerate(vehicles) if out["unavoidable"][0, i].item()),
        )
