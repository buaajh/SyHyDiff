"""Execution-time protection for emergency requests repeatedly deferred at a feasible turn."""

import json
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

MISSES = 2
GREEN_SECONDS = 5
PROGRESS_METRES = 1.0
COUNTERS = (
    "feasible",
    "skipped",
    "served",
    "forced_commands",
    "forced_greens",
    "replan_requested",
    "replan_succeeded",
    "replan_changed",
)


@dataclass
class Visit:
    task: str
    tls: str
    link: int
    stage: str
    grade: str
    since: int
    misses: int = 0
    forced_at: int | None = None
    green_start: int | None = None
    initial_distance: float = 0.0
    initial_queue: tuple = ()
    stalled_windows: int = 0
    request_replan: bool = False
    replanned: bool = False


def permitted(proposal, candidates, visits):
    """Select the most-deferred due request, within admissible, grade-compatible phases."""
    choices = []
    for visit, phases in candidates:
        # Never claim an opportunity if taking it would displace a higher-grade
        # serviceable request. Incompatible equal-grade requests rotate on debt.
        if visit.grade != "H":
            phases = [p for p in phases if all(p in q for v, q in candidates if v.grade == "H")]
        if phases:
            visits.append((visit, phases))
            if visit.misses >= MISSES:
                choices.append((visit, phases))
    if not choices:
        return proposal, None
    visit, phases = min(
        choices, key=lambda row: (row[0].grade != "H", -row[0].misses, row[0].since, row[0].task)
    )
    return (proposal, None) if proposal in phases else (phases[0], visit)


class ServiceOpportunities:
    def __init__(self):
        self.visits = {}
        self.links = {}
        self.decisions = {}
        self.events = []
        self.counts = Counter({name: 0 for name in COUNTERS})
        self.seconds = 0

    def event(self, kind, v, now, **extra):
        self.counts[kind] += 1
        self.events.append(
            dict(
                kind=kind,
                now=now,
                tls=v.tls,
                link=v.link,
                task=v.task,
                stage=v.stage,
                grade=v.grade,
                **extra,
            )
        )

    def visit(self, mission, tls, link, now):
        key = (mission.id, tls, link, mission.stage)
        if key not in self.visits:
            self.visits[key] = Visit(*key, mission.grade, now)
        return self.visits[key]

    def usable(self, conn, signals, v, distance):
        """Return a queue snapshot when the target turn has space and can use a green."""
        if v.tls not in self.links:
            self.links[v.tls] = conn.trafficlight.getControlledLinks(v.tls)
        veh = conn.vehicle
        lane = veh.getLaneID(v.task)
        route = veh.getRoute(v.task)
        idx = veh.getRouteIndex(v.task)
        if idx < 0 or idx + 1 >= len(route):
            return None
        exits = {
            out
            for inc, out, _ in self.links[v.tls][v.link]
            if inc == lane and conn.lane.getEdgeID(out) == route[idx + 1]
        }
        needed = veh.getLength(v.task) + veh.getMinGap(v.task)
        for out in sorted(exits):
            entry_space = min(
                (veh.getLanePosition(i) - veh.getLength(i) for i in conn.lane.getLastStepVehicleIDs(out)),
                default=conn.lane.getLength(out),
            )
            if entry_space >= needed:
                break
        else:
            return None
        pos = veh.getLanePosition(v.task)
        ahead = tuple(
            sorted(
                (i, veh.getLanePosition(i))
                for i in conn.lane.getLastStepVehicleIDs(lane)
                if i != v.task and veh.getLanePosition(i) > pos
            )
        )
        # A stopped queue can use the green even before the task reaches its head.
        head, head_pos = max(ahead, key=lambda item: item[1], default=(v.task, pos))
        head_distance = max(0.0, distance - (head_pos - pos))
        speed = veh.getSpeed(head)
        acceleration = veh.getAccel(head)
        cap = min(veh.getMaxSpeed(head), conn.lane.getMaxSpeed(lane))
        duration = signals.min_green
        acceleration_time = min(duration, max(0.0, cap - speed) / max(acceleration, 0.001))
        reachable = (speed + 0.5 * acceleration * acceleration_time) * acceleration_time + min(
            cap, speed + acceleration * acceleration_time
        ) * (duration - acceleration_time)
        return ahead if head_distance <= reachable else None

    def queue_can_use(self, conn, visit, ahead, lamps):
        if not ahead:
            return True
        lane = conn.vehicle.getLaneID(visit.task)
        # The queue head's intended turn is unobserved. Count service only when
        # any controlled turn from this lane can use the displayed phase.
        return all(
            lamps[i] in "Gg"
            for i, group in enumerate(self.links[visit.tls])
            if any(incoming == lane for incoming, _, _ in group)
        )

    @staticmethod
    def preview(guard, tls, current, phase, age, now):
        # choose() mutates only these audit counters; hypothetical decisions must not count.
        stats = guard.stats[tls]
        before = stats["interventions"], stats["infeasible"]
        try:
            actual = guard.choose(tls, current, phase, age, now)
            return actual, stats["infeasible"] == before[1]
        finally:
            stats["interventions"], stats["infeasible"] = before

    def phase(self, conn, signals, guard, tls, proposal, now, covered, missions):
        if now % 5 or not any(t == tls for t, _, _ in covered.values()):
            return proposal
        previous = self.decisions.get(tls)
        if previous and previous[0] == now:
            return previous[1] if previous[1] is not None else proposal
        self.decisions[tls] = now, None
        current = signals.active[tls]
        age = now - signals.start[tls]
        greens = signals.greens[tls]
        candidates = []
        available = []
        original, feasible = self.preview(guard, tls, current, proposal, age, now)
        if not feasible:
            return proposal
        for ident, (t, link, distance) in covered.items():
            if t == tls:
                v = self.visit(missions[ident], tls, link, now)
                ahead = self.usable(conn, signals, v, distance)
                if ahead is not None:
                    available.append((v, ahead))
        if not available:
            return proposal
        for v, ahead in available:
            phases = []
            for p, state in enumerate(greens):
                if state[v.link] not in "Gg" or not self.queue_can_use(conn, v, ahead, state):
                    continue
                if p != current and any(
                    conn.lane.getLastStepVehicleNumber(lane) for lane in signals.blockers[tls, p]
                ):
                    continue
                if self.preview(guard, tls, current, p, age, now) == (p, True):
                    phases.append(p)
            if phases:
                phases.sort(key=lambda p: (p != current, greens[p][v.link] != "G", p))
                candidates.append((v, phases))
        visits = []
        target, forced = permitted(original, candidates, visits)
        for v, phases in visits:
            self.event("feasible", v, now)
            # Commit the immediate actuator selection only. Independent observation
            # of actual lamps below confirms a forced switch after physical clearance.
            if target in phases:
                self.event("served", v, now)
                v.misses = 0
            else:
                self.event("skipped", v, now)
                v.misses += 1
        if forced is None:
            return proposal
        self.event("forced_commands", forced, now, original=original, target=target)
        self.decisions[tls] = now, target
        forced.forced_at = now
        return target

    def observe(self, conn, signals, missions, covered, now):
        self.seconds += 1
        active = {(i, tls, link, missions[i].stage) for i, (tls, link, _) in covered.items()}
        for key in self.visits.keys() - active:
            del self.visits[key]
        for ident, (tls, link, distance) in covered.items():
            v = self.visit(missions[ident], tls, link, now)
            lamps = conn.trafficlight.getRedYellowGreenState(tls)
            green = lamps[link] in "Gg"
            if green and v.forced_at is not None:
                self.event("forced_greens", v, now, commanded_at=v.forced_at)
                v.forced_at = None
            if v.replanned or v.request_replan:
                continue
            queue = self.usable(conn, signals, v, distance) if green else None
            if queue is None or not self.queue_can_use(conn, v, queue, lamps):
                v.green_start = None
                continue
            if v.green_start is not None and now - v.green_start >= GREEN_SECONDS:
                current = dict(queue)
                moved = v.initial_distance - distance >= PROGRESS_METRES or any(
                    i not in current or current[i] - pos >= PROGRESS_METRES for i, pos in v.initial_queue
                )
                v.stalled_windows = 0 if moved else v.stalled_windows + 1
                if v.stalled_windows >= 2:
                    v.request_replan = True
                    self.event("stalled_service", v, now)
                v.green_start = None
            if v.green_start is None:
                v.green_start, v.initial_distance, v.initial_queue = now, distance, queue

    def take_replan(self, m, tls, link, conn, now):
        v = self.visits.get((m.id, tls, link, m.stage))
        if not v or not v.request_replan or v.replanned:
            return None
        edge = conn.vehicle.getRoadID(m.id)
        if not edge or edge.startswith(":") or edge == m.destination:
            return None
        v.request_replan, v.replanned = False, True
        self.event("replan_requested", v, now)
        return v


@contextmanager
def install(path, radio, channel, signal_service):
    from . import sumo_run

    guard = ServiceOpportunities()
    guard.signal_service = signal_service
    guard.radio = radio
    guard.route_channel = channel
    from functools import partial

    with patch.object(sumo_run, "_execute", partial(sumo_run._execute, _opportunities=guard)):
        yield
    if guard.seconds != 3600:
        raise ValueError(f"Incomplete service opportunity audit: {guard.seconds} simulation steps")
    record = dict(
        schema=1, threshold=MISSES, seconds=guard.seconds, counts=dict(guard.counts), events=guard.events
    )
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)
