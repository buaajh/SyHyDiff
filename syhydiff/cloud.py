"""Causal, predictive cloud routing over actual SUMO lane connections.

This module never reads a running simulator.  Every dynamic cost/permission is
supplied in an already received TrafficSnapshot.  Windows are *entry* windows,
not promises of actual future green. Reservations coordinate modeled emergency
vehicles only; SUMO and the road/vehicle execution layers remain responsible for
physical safety. Queue costs are frozen within one search. With waiting allowed,
the earliest feasible movement-entry function is FIFO, so one earliest-arrival
label per lane suffices instead of materializing every second of a time graph.
"""

from __future__ import annotations

import heapq
import itertools
import math
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import RLock
from typing import Callable, Iterable, Mapping, Sequence


class NoRouteError(RuntimeError):
    """No legal route within the planning horizon; existing reservations survive."""


def _finite(value: float, name: str, minimum: float = 0.0) -> float:
    value = float(value)
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return value


def _permits(attrs: Mapping[str, str], vehicle_class: str) -> bool:
    allow = attrs.get("allow")
    deny = set(attrs.get("disallow", "").split())
    return (allow is None or "all" in allow.split() or vehicle_class in allow.split()) and not (
        "all" in deny or vehicle_class in deny
    )


def _change_allowed(value: str | None, vehicle_class: str) -> bool:
    return value is None or "all" in value.split() or vehicle_class in value.split()


@dataclass(frozen=True)
class Lane:
    id: str
    edge_id: str
    index: int
    length: float
    speed: float
    change_left: bool = True
    change_right: bool = True


@dataclass(frozen=True)
class Edge:
    id: str
    from_node: str
    to_node: str
    lanes: tuple[str, ...]
    length: float
    speed: float


@dataclass(frozen=True)
class Movement:
    id: str
    from_edge: str
    to_edge: str
    from_lane: str
    to_lane: str
    junction: str
    via_lanes: tuple[str, ...] = ()
    internal_length: float = 0.0
    internal_speed: float = 12.0
    tls_id: str | None = None
    link_index: int | None = None
    request_index: int | None = None
    direction: str = ""


class RoadNetwork:
    """External lanes plus legal movements, including internal connector length.

    Lateral changes use adjacent lanes and SUMO changeLeft/changeRight class
    permissions. A minimum distance/time is imposed by RoutingConfig; this is a
    routing approximation, not a continuous lane-change feasibility proof.
    """

    def __init__(
        self,
        lanes: Mapping[str, Lane],
        edges: Mapping[str, Edge],
        movements: Mapping[str, Movement],
        conflicts: Mapping[str, Iterable[str]],
        junction_positions: Mapping[str, tuple[float, float]] | None = None,
        vehicle_class: str = "emergency",
    ):
        self.lanes = dict(lanes)
        self.edges = dict(edges)
        self.movements = dict(movements)
        self.conflicts = {key: frozenset(value) for key, value in conflicts.items()}
        self.junction_positions = dict(junction_positions or {})
        self.vehicle_class = vehicle_class
        outgoing: dict[str, list[Movement]] = defaultdict(list)
        for movement in self.movements.values():
            outgoing[movement.from_lane].append(movement)
        self.outgoing = {lane: tuple(sorted(items, key=lambda m: m.id)) for lane, items in outgoing.items()}

    @classmethod
    def from_sumo(
        cls, path: str | Path, vehicle_class: str = "emergency", *, allow_uturns: bool = False
    ) -> "RoadNetwork":
        root = ET.parse(path).getroot()
        all_lanes: dict[str, tuple[ET.Element, str]] = {}
        lane_lookup: dict[tuple[str, int], str] = {}
        lane_defs: dict[str, Lane] = {}
        edge_defs: dict[str, Edge] = {}
        for edge in root.findall("edge"):
            eid = edge.get("id", "")
            external = edge.get("function") != "internal" and not eid.startswith(":")
            legal = []
            for lane in edge.findall("lane"):
                lid = lane.get("id", "")
                index = int(lane.get("index", "0"))
                all_lanes[lid] = (lane, eid)
                lane_lookup[eid, index] = lid
                if external and _permits(lane.attrib, vehicle_class):
                    length = _finite(float(lane.get("length", "0")), f"lane {lid} length")
                    speed = _finite(float(lane.get("speed", "0")), f"lane {lid} speed", 1e-9)
                    lane_defs[lid] = Lane(
                        lid,
                        eid,
                        index,
                        length,
                        speed,
                        _change_allowed(lane.get("changeLeft"), vehicle_class),
                        _change_allowed(lane.get("changeRight"), vehicle_class),
                    )
                    legal.append(lid)
            if legal:
                legal.sort(key=lambda lid: lane_defs[lid].index)
                edge_defs[eid] = Edge(
                    eid,
                    edge.get("from", ""),
                    edge.get("to", ""),
                    tuple(legal),
                    max(lane_defs[lid].length for lid in legal),
                    max(lane_defs[lid].speed for lid in legal),
                )

        junctions = {item.get("id", ""): item for item in root.findall("junction")}
        positions = {jid: (float(j.get("x", "0")), float(j.get("y", "0"))) for jid, j in junctions.items()}
        internal_next: dict[str, list[ET.Element]] = defaultdict(list)
        for connection in root.findall("connection"):
            lid = lane_lookup.get((connection.get("from", ""), int(connection.get("fromLane", "0"))))
            if lid is not None:
                internal_next[lid].append(connection)

        def connector(via: str, target_lane: str) -> tuple[tuple[str, ...], float, float] | None:
            if not via:
                return (), 0.0, 12.0
            # Usually one lane; two-stage junctions may have a second via lane.
            pending = deque([(via, (), 0.0, math.inf)])
            seen = set()
            while pending:
                lid, chain, distance, speed = pending.popleft()
                if lid in seen or lid not in all_lanes:
                    continue
                seen.add(lid)
                lane, _ = all_lanes[lid]
                if not _permits(lane.attrib, vehicle_class):
                    continue
                chain = chain + (lid,)
                distance += float(lane.get("length", "0"))
                speed = min(speed, float(lane.get("speed", "12")))
                continuations = internal_next.get(lid, ())
                for item in continuations:
                    to_lane = lane_lookup.get((item.get("to", ""), int(item.get("toLane", "0"))))
                    next_via = item.get("via", "")
                    if next_via and next_via not in chain:
                        pending.append((next_via, chain, distance, speed))
                    elif to_lane == target_lane:
                        return chain, distance, max(speed, 1e-6)
                # Minimal hand-authored nets may omit internal continuation rows.
                if not continuations:
                    return chain, distance, max(speed, 1e-6)
            return None

        moves: dict[str, Movement] = {}
        request_foes: dict[str, set[int] | None] = {}
        by_junction: dict[str, list[str]] = defaultdict(list)
        for connection in root.findall("connection"):
            source = connection.get("from", "")
            target = connection.get("to", "")
            if source not in edge_defs or target not in edge_defs:
                continue
            if not allow_uturns and connection.get("dir") == "t":
                continue
            if not _permits(connection.attrib, vehicle_class):
                continue
            a = lane_lookup.get((source, int(connection.get("fromLane", "0"))))
            b = lane_lookup.get((target, int(connection.get("toLane", "0"))))
            if a not in lane_defs or b not in lane_defs:
                continue
            internal = connector(connection.get("via", ""), b)
            if internal is None:
                continue
            via, distance, speed = internal
            jid = edge_defs[source].to_node
            junction = junctions.get(jid)
            request_index = None
            foes = None
            if junction is not None:
                int_lanes = junction.get("intLanes", "").split()
                if via and via[0] in int_lanes:
                    request_index = int_lanes.index(via[0])
                    request = next(
                        (
                            r
                            for r in junction.findall("request")
                            if int(r.get("index", "-1")) == request_index
                        ),
                        None,
                    )
                    if request is not None and request.get("foes") is not None:
                        foes = {
                            index
                            for index, bit in enumerate(reversed(request.get("foes", "")))
                            if bit == "1"
                        }
            mid = f"{a}->{b}"
            if mid in moves:
                mid += f"@{connection.get('via', '')}:{connection.get('linkIndex', '')}"
            movement = Movement(
                mid,
                source,
                target,
                a,
                b,
                jid,
                via,
                distance,
                speed,
                connection.get("tl"),
                int(connection.get("linkIndex")) if connection.get("linkIndex") is not None else None,
                request_index,
                connection.get("dir", ""),
            )
            moves[mid] = movement
            request_foes[mid] = foes
            by_junction[jid].append(mid)
        conflicts: dict[str, set[str]] = {mid: set() for mid in moves}
        for mids in by_junction.values():
            for a_id, b_id in itertools.combinations(mids, 2):
                a, b = moves[a_id], moves[b_id]
                fa, fb = request_foes[a_id], request_foes[b_id]
                conflict = (
                    a.from_lane == b.from_lane
                    or a.to_lane == b.to_lane
                    or fa is None
                    or fb is None
                    or b.request_index in fa
                    or a.request_index in fb
                )
                if conflict:
                    conflicts[a_id].add(b_id)
                    conflicts[b_id].add(a_id)
        return cls(lane_defs, edge_defs, moves, conflicts, positions, vehicle_class)

    def reachable_exit_lanes(self, lane_id: str) -> tuple[tuple[str, int], ...]:
        lane = self.lanes[lane_id]
        indexed = {self.lanes[lid].index: lid for lid in self.edges[lane.edge_id].lanes}
        pending = deque([(lane_id, 0)])
        found = {lane_id}
        result = []
        while pending:
            current, count = pending.popleft()
            result.append((current, count))
            item = self.lanes[current]
            for index, allowed in ((item.index + 1, item.change_left), (item.index - 1, item.change_right)):
                other = indexed.get(index)
                if allowed and other is not None and other not in found:
                    found.add(other)
                    pending.append((other, count + 1))
        return tuple(result)


@dataclass(frozen=True)
class RoutingConfig:
    time_step: float = 1.0
    horizon: float = 600.0
    clearance_time: float = 1.0
    lane_change_time: float = 2.0
    lane_change_distance: float = 10.0
    default_movement_capacity: int = 1
    max_expansions: int = 200_000

    def __post_init__(self):
        for name in ("time_step", "horizon"):
            _finite(getattr(self, name), name, 1e-9)
        for name in ("clearance_time", "lane_change_time", "lane_change_distance"):
            _finite(getattr(self, name), name)
        if self.default_movement_capacity < 1 or self.max_expansions < 1:
            raise ValueError("capacity and max_expansions must be positive")


@dataclass(frozen=True)
class TrafficSnapshot:
    generated_at: float
    received_at: float
    edge_travel_times: Mapping[str, float] = field(default_factory=dict)
    edge_queue_delays: Mapping[str, float] = field(default_factory=dict)
    movement_queue_delays: Mapping[str, float] = field(default_factory=dict)
    movement_windows: Mapping[str, Sequence[tuple[float, float]]] = field(default_factory=dict)
    movement_capacities: Mapping[str, int] = field(default_factory=dict)
    blocked_edges: frozenset[str] = frozenset()

    def travel_time_at(self, edge_id: str, entry_time: float, fallback: float) -> float:
        return self.edge_travel_times.get(edge_id, fallback)

    def __post_init__(self):
        generated = _finite(self.generated_at, "generated_at")
        received = _finite(self.received_at, "received_at")
        if generated > received:
            raise ValueError("a snapshot cannot be received before it is generated")
        for name in ("edge_travel_times", "edge_queue_delays", "movement_queue_delays"):
            copied = {key: _finite(value, f"{name}[{key}]") for key, value in getattr(self, name).items()}
            object.__setattr__(self, name, copied)
        windows = {}
        for key, values in self.movement_windows.items():
            normalized = []
            for start, end in values:
                start, end = _finite(start, "window start"), _finite(end, "window end")
                if start >= end:
                    raise ValueError("movement windows must have positive duration")
                normalized.append((start, end))
            windows[key] = tuple(sorted(normalized))
        object.__setattr__(self, "movement_windows", windows)
        capacities = dict(self.movement_capacities)
        if any(not isinstance(value, int) or value < 1 for value in capacities.values()):
            raise ValueError("movement capacities must be positive integers")
        object.__setattr__(self, "movement_capacities", capacities)
        object.__setattr__(self, "blocked_edges", frozenset(self.blocked_edges))


def _priority(value: str | int) -> int:
    if value in (2, "H", "high", "critical", "特急"):
        return 2
    if value in (1, "L", "low", "urgent", "紧急"):
        return 1
    if value in (0, "normal", "ordinary", "普通"):
        return 0
    raise ValueError(f"unknown priority {value!r}")


@dataclass(frozen=True)
class PlanningRequest:
    task_id: str
    current_edge: str
    target_edge: str
    start_time: float
    priority: str | int = "L"
    stage: str = "outbound"
    current_position: float = 0.0
    target_position: float | None = None
    current_lane: str | None = None
    target_lane: str | None = None
    task_type: str = "roundtrip"
    max_speed: float = 12.0
    vehicle_length: float = 5.0
    observed_at: float | None = None

    @property
    def effective_priority(self) -> int:
        value = _priority(self.priority)
        if self.stage in ("service", "completed", "complete", "handoff"):
            return 0
        if self.task_type in ("single", "oneway", "one-way", "outbound") and self.stage in (
            "return",
            "return_wait",
        ):
            return 0
        return value


@dataclass(frozen=True)
class Reservation:
    task_id: str
    movement_id: str
    start: float
    end: float
    priority: int
    stage: str
    tls_id: str | None = None
    link_index: int | None = None


@dataclass(frozen=True)
class Traversal:
    edge_id: str
    lane_id: str
    entry_time: float
    exit_time: float
    start_position: float
    end_position: float
    movement_id: str | None = None
    movement_entry: float | None = None
    movement_exit: float | None = None
    wait_time: float = 0.0
    exit_lane_id: str | None = None


@dataclass(frozen=True)
class RoutePlan:
    task_id: str
    edges: tuple[str, ...]
    lanes: tuple[str, ...]
    arrival_time: float
    traversals: tuple[Traversal, ...]
    reservations: tuple[Reservation, ...]
    start_time: float
    snapshot_generated_at: float
    snapshot_received_at: float
    priority: int
    stage: str
    version: int = 1

    def next_turn(self, after: float | None = None, tls_id: str | None = None) -> Reservation | None:
        """Next predicted movement, optionally restricted to one signal controller."""
        after = self.start_time if after is None else after
        return next(
            (
                item
                for item in self.reservations
                if item.end > after and (tls_id is None or item.tls_id == tls_id)
            ),
            None,
        )

    def remaining_edges(self, current_edge: str, route_index: int = 0) -> tuple[str, ...]:
        """Return a still-present suffix; never splice a route at a passed edge."""
        for index in range(max(0, route_index), len(self.edges)):
            if self.edges[index] == current_edge:
                return self.edges[index:]
        raise NoRouteError(f"current edge {current_edge!r} is not in the remaining planned route")


class SpaceTimeRouter:
    """Sequential movement-capacity planning with atomic task-plan replacement.

    plan_batch orders simultaneous requests by effective grade, then release
    time and task ID. It does not evict previously accepted lower-grade plans;
    local road execution must apply the separately defined H>L service rule.
    Ordinary return trips have priority zero. Their reservations represent only
    predicted physical occupancy, never an emergency request or right of way.
    """

    def __init__(self, network: RoadNetwork, config: RoutingConfig | None = None):
        self.network = network
        self.config = config or RoutingConfig()
        self._reservations: dict[str, tuple[Reservation, ...]] = {}
        self._plans: dict[str, RoutePlan] = {}
        self._lock = RLock()

    @property
    def reservations(self) -> tuple[Reservation, ...]:
        with self._lock:
            return tuple(item for values in self._reservations.values() for item in values)

    def get_plan(self, task_id: str) -> RoutePlan | None:
        with self._lock:
            return self._plans.get(task_id)

    def cancel(self, task_id: str) -> None:
        with self._lock:
            self._reservations.pop(task_id, None)
            self._plans.pop(task_id, None)

    def prune(self, before: float) -> None:
        """Drop expired reservations; retain recorded plans for caller inspection."""
        before = _finite(before, "before")
        with self._lock:
            self._reservations = {
                task: tuple(item for item in items if item.end > before)
                for task, items in self._reservations.items()
            }

    def _tick(self, value: float) -> float:
        return math.ceil(value / self.config.time_step - 1e-10) * self.config.time_step

    @staticmethod
    def _lookup(mapping: Mapping, movement: Movement, default):
        if movement.id in mapping:
            return mapping[movement.id]
        alias = f"{movement.tls_id}:{movement.link_index}"
        return mapping.get(alias, default)

    def _entry(
        self,
        movement: Movement,
        earliest: float,
        occupied: float,
        request: PlanningRequest,
        snapshot: TrafficSnapshot,
        by_movement: Mapping[str, tuple[Reservation, ...]],
        deadline: float,
    ) -> float | None:
        windows = self._lookup(snapshot.movement_windows, movement, None)
        capacity = self._lookup(
            snapshot.movement_capacities, movement, self.config.default_movement_capacity
        )
        candidate = self._tick(earliest)
        own = by_movement.get(movement.id, ())
        foes = tuple(
            item for mid in self.network.conflicts.get(movement.id, ()) for item in by_movement.get(mid, ())
        )
        while candidate <= deadline:
            if windows is not None:
                window = next(((a, b) for a, b in windows if b > candidate), None)
                if window is None:
                    return None
                candidate = self._tick(max(candidate, window[0]))
                if candidate >= window[1]:
                    candidate = self._tick(window[1])
                    continue
            end = candidate + occupied
            blocking = [item for item in foes if item.start < end - 1e-9 and item.end > candidate + 1e-9]
            if blocking:
                candidate = self._tick(min(item.end for item in blocking))
                continue
            overlaps = [item for item in own if item.start < end - 1e-9 and item.end > candidate + 1e-9]
            # Check peak simultaneous occupancy, not total count of overlaps.
            events = [(max(candidate, item.start), 1, item) for item in overlaps]
            events += [(min(end, item.end), -1, item) for item in overlaps]
            active: list[Reservation] = []
            blocked_until = None
            for _, sign, item in sorted(events, key=lambda row: (row[0], row[1])):
                if sign < 0:
                    if item in active:
                        active.remove(item)
                else:
                    active.append(item)
                    if len(active) >= capacity:
                        blocked_until = min(value.end for value in active)
                        break
            if blocked_until is not None:
                candidate = self._tick(blocked_until)
                continue
            return candidate if candidate <= deadline else None
        return None

    def _validate(self, request: PlanningRequest, snapshot: TrafficSnapshot) -> None:
        _finite(request.start_time, "start_time")
        _finite(request.current_position, "current_position")
        _finite(request.max_speed, "max_speed", 1e-9)
        _finite(request.vehicle_length, "vehicle_length")
        if request.target_position is not None:
            _finite(request.target_position, "target_position")
        if not request.task_id:
            raise ValueError("task_id cannot be empty")
        request.effective_priority
        if request.stage not in (
            "outbound",
            "return",
            "return_wait",
            "service",
            "completed",
            "complete",
            "handoff",
            "pending",
        ):
            raise ValueError(f"unknown task stage {request.stage!r}")
        if request.task_type not in ("roundtrip", "round-trip", "single", "oneway", "one-way", "outbound"):
            raise ValueError(f"unknown task type {request.task_type!r}")
        if snapshot.received_at > request.start_time:
            raise ValueError("routing cannot use a snapshot that has not yet arrived")
        if request.observed_at is not None:
            _finite(request.observed_at, "observed_at")
            if request.observed_at > snapshot.received_at:
                raise ValueError("vehicle observation is newer than the received snapshot")
        for key in (request.current_edge, request.target_edge):
            if key not in self.network.edges:
                raise NoRouteError(f"edge {key!r} has no permitted {self.network.vehicle_class} lane")
        for lid, eid in (
            (request.current_lane, request.current_edge),
            (request.target_lane, request.target_edge),
        ):
            if lid is not None and (
                lid not in self.network.lanes or self.network.lanes[lid].edge_id != eid
            ):
                raise NoRouteError(f"lane {lid!r} is not a permitted lane of {eid!r}")
        if request.current_position > self.network.edges[request.current_edge].length + 1e-6:
            raise ValueError("current_position exceeds edge length")
        if (
            request.target_position is not None
            and request.target_position > self.network.edges[request.target_edge].length + 1e-6
        ):
            raise ValueError("target_position exceeds edge length")

    def plan(
        self,
        request: PlanningRequest,
        snapshot: TrafficSnapshot | None = None,
        *,
        accept: Callable[[RoutePlan], None] | None = None,
    ) -> RoutePlan:
        snapshot = snapshot or TrafficSnapshot(request.start_time, request.start_time)
        self._validate(request, snapshot)
        with self._lock:
            plan = self._search(request, snapshot)
            previous = self._plans.get(request.task_id)
            plan = replace(plan, version=previous.version + 1 if previous is not None else 1)
            # An external route setter can reject a stale/illegal suffix. Invoke
            # it before publishing either the plan or its replacement slots.
            if accept is not None:
                accept(plan)
            # Search did not mutate any shared state. Preserve already-started
            # clearance reservations when replacing a task's future suffix.
            in_flight = tuple(
                item
                for item in self._reservations.get(request.task_id, ())
                if item.start < request.start_time < item.end
            )
            self._reservations[request.task_id] = in_flight + plan.reservations
            self._plans[request.task_id] = plan
            return plan

    def plan_batch(
        self, requests: Iterable[PlanningRequest], snapshot: TrafficSnapshot
    ) -> tuple[RoutePlan, ...]:
        requests = tuple(requests)
        if len({item.task_id for item in requests}) != len(requests):
            raise ValueError("a planning batch cannot contain duplicate task IDs")
        ordered = sorted(
            requests, key=lambda item: (-item.effective_priority, item.start_time, item.task_id)
        )
        with self._lock:
            old_reservations, old_plans = self._reservations.copy(), self._plans.copy()
            try:
                return tuple(self.plan(item, snapshot) for item in ordered)
            except Exception:
                self._reservations, self._plans = old_reservations, old_plans
                raise

    def _search(self, request: PlanningRequest, snapshot: TrafficSnapshot) -> RoutePlan:
        net, cfg = self.network, self.config
        deadline = request.start_time + cfg.horizon
        by_movement: dict[str, list[Reservation]] = defaultdict(list)
        for task, values in self._reservations.items():
            if task != request.task_id:
                for value in values:
                    if value.end > request.start_time:
                        by_movement[value.movement_id].append(value)
        occupancy = {mid: tuple(values) for mid, values in by_movement.items()}
        start_lanes = (
            (request.current_lane,) if request.current_lane else net.edges[request.current_edge].lanes
        )
        serial = itertools.count()
        frontier = []
        best: dict[tuple[str, bool], float] = {}
        parents: dict[tuple[str, bool], tuple[tuple[str, bool], Traversal, Reservation]] = {}
        for lid in start_lanes:
            if request.current_position <= net.lanes[lid].length + 1e-6:
                state = (lid, True)
                best[state] = request.start_time
                heapq.heappush(frontier, (request.start_time, next(serial), state))
        best_goal: tuple[float, tuple[str, bool], Traversal] | None = None
        expansions = 0
        while frontier:
            now, _, state = heapq.heappop(frontier)
            if now > best[state] + 1e-9:
                continue
            if best_goal is not None and now >= best_goal[0]:
                break
            expansions += 1
            if expansions > cfg.max_expansions:
                raise NoRouteError("routing search exceeded max_expansions")
            lid, initial = state
            entry_lane = net.lanes[lid]
            edge = net.edges[entry_lane.edge_id]
            if edge.id in snapshot.blocked_edges:
                continue
            position = request.current_position if initial else 0.0
            remaining = max(0.0, entry_lane.length - position)
            for exit_lid, changes in net.reachable_exit_lanes(lid):
                exit_lane = net.lanes[exit_lid]
                if changes * cfg.lane_change_distance > remaining + 1e-9:
                    continue
                speed = min(request.max_speed, entry_lane.speed, exit_lane.speed)
                predicted_full = snapshot.travel_time_at(edge.id, now, edge.length / speed)
                full_time = max(predicted_full, edge.length / speed)
                # A destination on this edge is reachable only in its forward direction.
                target_pos = (
                    exit_lane.length if request.target_position is None else request.target_position
                )
                if (
                    edge.id == request.target_edge
                    and (request.target_lane is None or exit_lid == request.target_lane)
                    and position <= target_pos <= exit_lane.length + 1e-9
                    and changes * cfg.lane_change_distance <= target_pos - position + 1e-9
                ):
                    duration = max(
                        full_time * (target_pos - position) / max(edge.length, 1e-9),
                        changes * cfg.lane_change_time,
                    )
                    arrival = self._tick(now + duration)
                    if arrival <= deadline and (best_goal is None or arrival < best_goal[0]):
                        traversal = Traversal(
                            edge.id, lid, now, arrival, position, target_pos, exit_lane_id=exit_lid
                        )
                        best_goal = (arrival, state, traversal)
                distance = max(0.0, exit_lane.length - position)
                duration = max(
                    full_time * distance / max(edge.length, 1e-9), changes * cfg.lane_change_time
                )
                lane_end = self._tick(now + duration)
                for movement in net.outgoing.get(exit_lid, ()):
                    if movement.to_edge in snapshot.blocked_edges:
                        continue
                    queued = snapshot.edge_queue_delays.get(edge.id, 0.0) + self._lookup(
                        snapshot.movement_queue_delays, movement, 0.0
                    )
                    crossing = self._tick(
                        movement.internal_length / min(request.max_speed, movement.internal_speed)
                    )
                    occupied = max(
                        cfg.time_step,
                        crossing
                        + cfg.clearance_time
                        + request.vehicle_length / min(request.max_speed, movement.internal_speed),
                    )
                    occupied = self._tick(occupied)
                    when = self._entry(
                        movement, lane_end + queued, occupied, request, snapshot, occupancy, deadline
                    )
                    if when is None:
                        continue
                    arrival = when + crossing
                    if arrival > deadline:
                        continue
                    next_state = (movement.to_lane, False)
                    if arrival >= best.get(next_state, math.inf) - 1e-9:
                        continue
                    traversal = Traversal(
                        edge.id,
                        lid,
                        now,
                        when,
                        position,
                        exit_lane.length,
                        movement.id,
                        when,
                        arrival,
                        when - lane_end,
                        exit_lid,
                    )
                    reservation = Reservation(
                        request.task_id,
                        movement.id,
                        when,
                        when + occupied,
                        request.effective_priority,
                        request.stage,
                        movement.tls_id,
                        movement.link_index,
                    )
                    parents[next_state] = (state, traversal, reservation)
                    best[next_state] = arrival
                    heapq.heappush(frontier, (arrival, next(serial), next_state))
        if best_goal is None:
            raise NoRouteError(
                f"no legal route from {request.current_edge!r} to {request.target_edge!r} within {cfg.horizon:g}s"
            )
        arrival, state, last = best_goal
        traversals = [last]
        reservations = []
        while state in parents:
            previous, traversal, reservation = parents[state]
            traversals.append(traversal)
            reservations.append(reservation)
            state = previous
        traversals.reverse()
        reservations.reverse()
        return RoutePlan(
            request.task_id,
            tuple(item.edge_id for item in traversals),
            tuple(item.lane_id for item in traversals),
            arrival,
            tuple(traversals),
            tuple(reservations),
            request.start_time,
            snapshot.generated_at,
            snapshot.received_at,
            request.effective_priority,
            request.stage,
        )


__all__ = [
    "RoadNetwork",
    "RoutingConfig",
    "TrafficSnapshot",
    "PlanningRequest",
    "RoutePlan",
    "Reservation",
    "Traversal",
    "SpaceTimeRouter",
    "NoRouteError",
    "Lane",
    "Edge",
    "Movement",
]
