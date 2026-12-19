"""Run SyHyDiff with native SUMO traffic and missions dispatched through TraCI."""

from __future__ import annotations

import json
import math
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Mission:
    id: str
    release: int
    grade: str
    roundtrip: bool
    home: str
    home_lane: int
    home_pos: float
    scene: str
    scene_lane: int
    scene_pos: float
    stage: str = "pending"
    scene_time: int | None = None
    home_time: int | None = None
    completion: int | None = None
    last_intersection: str = ""
    rev: int = 0
    anchors: dict = field(default_factory=dict)
    anchor_links: dict = field(default_factory=dict)

    @property
    def priority(self):
        return self.stage == "outbound" or (self.stage == "return" and self.roundtrip)

    @property
    def destination(self):
        return self.home if self.stage in {"return", "service"} else self.scene


class RoadData:
    def __init__(self, net, base_info, network):
        xml = ET.parse(net).getroot()
        self.centres = {r["id"]: tuple(r["xy"]) for r in base_info["signals"]}
        self.radio = {key: key for key in self.centres}
        if network == "ing":
            groups = json.loads((ROOT / "configs/rsu_groups.json").read_text(encoding="utf-8-sig"))
            for g in groups["groups"]:
                tls = g["tls_ids"]
                center = tuple(sum(self.centres[i][d] for i in tls) / len(tls) for d in (0, 1))
                for i in tls:
                    self.centres[i] = center
                    self.radio[i] = g["group_id"]
        self.geometry = {}
        for edge in xml.findall("edge"):
            if edge.get("function") == "internal":
                continue
            allowed = []
            for lane in edge.findall("lane"):
                allow = lane.get("allow", "").split()
                deny = lane.get("disallow", "").split()
                if (not allow or "all" in allow or {"passenger", "emergency"}.issubset(allow)) and not {
                    "all",
                    "passenger",
                    "emergency",
                }.intersection(deny):
                    allowed.append((int(lane.get("index")), float(lane.get("length"))))
            if allowed:
                self.geometry[edge.get("id")] = allowed
        self.internal = defaultdict(set)
        # Collect every internal lane of each signalised junction, including
        # multi-segment turns whose last via lane is not on the entry connection.
        signal_junction = {s["id"]: s["node"] for s in base_info["signals"]}
        junctions = {j.get("id"): j for j in xml.findall("junction")}
        destinations = {e.get("id"): e.get("to") for e in xml.findall("edge")}
        for c in xml.findall("connection"):
            tls = c.get("tl")
            if not tls:
                continue
            via = c.get("via")
            if via:
                self.internal[tls].add(via)
            j = junctions.get(destinations.get(c.get("from"), signal_junction.get(tls)))
            if j is not None:
                self.internal[tls].update(j.get("intLanes", "").split())


class Signals:
    """Apply one commanded green via legal yellow and physical junction clearance."""

    def __init__(self, conn, roads, min_green=5, max_green=60, yellow=3, all_red=1):
        self.conn = conn
        self.roads = roads
        self.min_green = min_green
        self.max_green = max_green
        self.yellow = yellow
        self.all_red = all_red
        self.greens = {}
        self.inlanes = {}
        self.phase_lanes = {}
        self.movement_lanes = {}
        self.active = {}
        self.clearing = {}
        self.start = {}
        self.switches = 0
        self.clearance_holds = 0
        for tls in conn.trafficlight.getIDList():
            logics = conn.trafficlight.getAllProgramLogics(tls)
            logic = next((l for l in logics if l.programID == conn.trafficlight.getProgram(tls)), logics[0])
            states = list(
                dict.fromkeys(
                    p.state.replace("s", "r")
                    for p in logic.phases
                    if set(p.state) & set("Gg") and not set(p.state) & set("yY")
                )
            )
            if not states:
                continue
            self.greens[tls] = states
            links = conn.trafficlight.getControlledLinks(tls)
            self.movement_lanes[tls] = [{c[0] for c in group} for group in links]
            self.inlanes[tls] = {c[0] for group in links for c in group}
            self.phase_lanes[tls] = [
                {c[0] for i, group in enumerate(links) if state[i] in "Gg" for c in group}
                for state in states
            ]

    def acquire(self, tls, now):
        if tls in self.active:
            return True
        state = self.conn.trafficlight.getRedYellowGreenState(tls).replace("s", "r")
        if state not in self.greens[tls]:
            return False  # Native transition is allowed to finish.
        spent = self.conn.trafficlight.getSpentDuration(tls)
        self.active[tls] = self.greens[tls].index(state)
        self.start[tls] = now - int(spent)
        self.conn.trafficlight.setRedYellowGreenState(tls, state)
        return True

    from .fixed_clearance import apply_timed_transition as tick

    def queues(self, tls):
        return [
            sum(self.conn.lane.getLastStepHaltingNumber(l) for l in lanes)
            for lanes in self.phase_lanes[tls]
        ]

    def apply(self, tls, target, now):
        if tls in self.clearing or now - self.start[tls] < self.min_green:
            return
        current = self.active[tls]
        if current == target:
            return
        self.conn.trafficlight.setRedYellowGreenState(
            tls, "".join("y" if c in "Gg" else "r" for c in self.greens[tls][current])
        )
        self.clearing[tls] = (now, target)
        self.switches += 1


@dataclass
class Delivery:
    due: int
    started: int
    tls: str
    initial_phase: int
    versions: dict
    movements: dict
    choice: object


def first_signal(conn, roads, ident, radius):
    tls = conn.vehicle.getNextTLS(ident)
    if not tls:
        return None
    intersection, link, distance, _ = tls[0]
    if intersection not in roads.centres or distance < 0:
        return None
    if math.dist(roads.centres[intersection], conn.vehicle.getPosition(ident)) > radius:
        return None
    return intersection, link, distance


def target_stop(conn, mission, edge, index, position):
    # Long parking duration allows the event loop to finish service at the
    # specified time; the same physical vehicle then starts its return leg.
    conn.vehicle.setStop(mission.id, edge, pos=position, laneIndex=index, duration=86400, flags=1)


def apply_speed(conn, ident, accel):
    speed = conn.vehicle.getSpeed(ident)
    target = max(0.0, min(12.0, speed + max(-3.4, min(1.9, float(accel)))))
    leader = conn.vehicle.getLeader(ident, 100.0)
    if leader and leader[0]:
        other, gap = leader
        safe = conn.vehicle.getFollowSpeed(
            ident, speed, max(0.0, gap), conn.vehicle.getSpeed(other), conn.vehicle.getDecel(other), other
        )
        target = min(target, max(0.0, safe))
    # speedMode=31 also obliges SUMO to respect red signals, right-of-way,
    # car-following and physical limits even after a stale speed request.
    conn.vehicle.setSpeed(ident, target)


def service_forecast(phases, state, remaining, now, lookahead):
    """Extrapolate the native cyclic plan from the received current lamp state.

    The native cycle is a prediction. Diffusion may execute a different phase.
    A custom yellow or all-red transition can differ from a native row; in
    this case use the observed state for its remaining interval and restart
    the reference cycle. All generated intervals are absolute simulation times.
    """
    n = len(state)
    end = now + lookahead
    begin = now
    index = next(
        (i for i, (_, s) in enumerate(phases) if s.replace("s", "r") == state.replace("s", "r")), -1
    )
    default_duration = phases[index][0] if index >= 0 else 2
    initial = max(1, min(remaining, default_duration, 60))
    intervals = [[] for _ in range(n)]
    duration = initial
    signals = state
    while begin < end:
        until = min(end, begin + duration)
        for k, c in enumerate(signals):
            if c not in "Gg":
                continue
            if intervals[k] and intervals[k][-1][1] == begin:
                intervals[k][-1] = (intervals[k][-1][0], until)
            else:
                intervals[k].append((begin, until))
        begin = until
        index = (index + 1) % len(phases)
        duration, signals = phases[index]
    return intervals


def discharge_windows(intervals, seconds):
    """Consume observed queue service only during available green time."""
    result = []
    for begin, end in intervals:
        used = min(end - begin, seconds)
        seconds -= used
        if begin + used < end:
            result.append((begin + used, end))
    return tuple(result)


def _execute(conn, args, info, roads, controller, router, cloud, mission_list, *, signals, _opportunities):
    """Apply one-second actions and negotiate priority at five-second decision boundaries."""
    from traci.exceptions import TraCIException

    from .controller import CloudPrior, JunctionInput, VehicleInput, plan_diagnostics
    from .traffic_control import local_arrival

    support = _opportunities.signal_service(conn, signals)
    choose_background = support.choose
    red_monitor = None
    limit = getattr(args, "max_red", None)
    threshold = limit or getattr(args, "audit_red", None)
    if threshold is not None:
        from .red_limit import RedLimitGuard

        red_monitor = RedLimitGuard(
            signals.greens,
            max_red=threshold,
            min_green=signals.min_green,
            max_green=signals.max_green,
            yellow=signals.yellow,
            all_red=signals.all_red,
            decision_stride=5,
        )

    def admissible_phase(tls, target, now):
        age = now - signals.start[tls]
        if limit is None or age < signals.min_green:
            return target
        target = _opportunities.phase(conn, signals, red_monitor, tls, target, now, covered, missions)
        return red_monitor.choose(tls, signals.active[tls], target, age, now)

    stats = Counter()
    inference_times = []
    events = []
    pending = {}
    held_speed = {}
    forced = set()

    def discard_speeds(tls):
        for ident, plan in list(held_speed.items()):
            if plan[2] == tls:
                del held_speed[ident]

    missions = {m.id: m for m in mission_list}
    mission_by_release = defaultdict(list)
    for m in mission_list:
        mission_by_release[m.release].append(m)
    traces = []
    radio = _opportunities.radio
    radio.bind(
        conn,
        roads,
        signals,
        missions,
        controller,
        args,
        choose_background,
        admissible_phase,
        _opportunities,
        held_speed,
        stats,
        inference_times,
        traces,
    )
    for now in range(args.seconds):
        signals.tick(now)
        if now % 5 == 0:
            support.refresh(now)
        present = set(conn.vehicle.getIDList())
        for m in sorted(mission_by_release[now], key=lambda mission: (mission.grade != "H", mission.id)):
            departure = now + 5
            route = cloud(m, m.home, m.scene, now, m.home_pos, departure=departure)
            conn.route.add("dispatch_" + m.id, route)
            conn.vehicle.add(
                m.id,
                "dispatch_" + m.id,
                typeID="emvType",
                depart=str(departure),
                departLane=str(m.home_lane),
                departPos=str(m.home_pos),
            )
            target_stop(conn, m, m.scene, m.scene_lane, m.scene_pos)
            m.stage = "outbound"
            stats["released_tasks"] += 1
        grouped = defaultdict(list)
        covered = {}

        def priority_order(ident):
            m = missions[ident]
            rank = 2 if m.grade == "H" else 1
            return -(rank if m.priority or (m.stage == "service" and m.roundtrip) else 0), ident

        for ident in sorted(present.intersection(missions), key=priority_order):
            m = missions[ident]
            if m.stage == "handoff":
                if now >= m.home_time + 3:
                    conn.vehicle.remove(ident)
                    m.stage = "done"
                continue
            if m.stage == "service":
                if now >= m.scene_time + 20:
                    route = cloud(m, m.scene, m.home, now, m.scene_pos)
                    conn.vehicle.resume(ident)
                    conn.vehicle.setRoute(ident, route)
                    target_stop(conn, m, m.home, m.home_lane, m.home_pos)
                    m.stage = "return"
                    m.last_intersection = ""
                continue
            if m.stage not in ("outbound", "return"):
                continue
            if conn.vehicle.isStoppedParking(ident):
                if m.stage == "outbound":
                    m.scene_time = now
                    m.stage = "service"
                    if not m.roundtrip:
                        m.completion = now
                else:
                    m.home_time = now
                    m.stage = "handoff"
                    if m.roundtrip:
                        m.completion = now
                router.cancel(m.id)
                m.anchors.clear()
                m.anchor_links.clear()
                held_speed.pop(ident, None)
                conn.vehicle.setSpeed(ident, -1)
                continue
            if not m.priority:
                continue
            approaching = first_signal(conn, roads, ident, args.radius)
            if not approaching:
                m.last_intersection = ""
                continue
            tls, link, d = approaching
            if tls not in signals.greens:
                continue
            retry = _opportunities.take_replan(m, tls, link, conn, now)
            if tls != m.last_intersection or retry:
                stats["rsu_entries"] += int(tls != m.last_intersection)
                edge = conn.vehicle.getRoadID(ident)
                if edge and not edge.startswith(":") and edge != m.destination:
                    try:
                        if retry:
                            old_tail = conn.vehicle.getRoute(ident)[conn.vehicle.getRouteIndex(ident) :]
                        old_rev = m.rev
                        cloud(
                            m, edge, m.destination, now, conn.vehicle.getLanePosition(ident), install=True
                        )
                        stats["rolling_routes"] += 1
                        if retry:
                            _opportunities.event("replan_succeeded", retry, now)
                            tail = conn.vehicle.getRoute(ident)[conn.vehicle.getRouteIndex(ident) :]
                            if tail != old_tail:
                                _opportunities.event(
                                    "replan_changed", retry, now, old=list(old_tail), new=list(tail)
                                )
                        if old_rev != m.rev:
                            held_speed.pop(ident, None)
                    except (RuntimeError, ValueError, TraCIException):
                        stats["route_update_rejected"] += 1
                m.last_intersection = tls
                approaching = first_signal(conn, roads, ident, args.radius)
                if not approaching:
                    continue
                tls, link, d = approaching
            covered[ident] = (tls, link, d)
            grouped[tls].append(m)
        # Starting a control cycle uses only reports from vehicles in coverage.
        # Each accepted plan is later checked against the current route and TLS.
        if now % 5 == 0:
            priors = defaultdict(list)
            for m in mission_list:
                if not m.priority:
                    continue
                for tls, arrival in m.anchors.items():
                    if (
                        arrival < now
                        or arrival > now + controller.model.config.horizon
                        or tls not in signals.greens
                    ):
                        continue
                    if m.id in covered and covered[m.id][0] == tls:
                        continue
                    priors[tls].append(
                        CloudPrior(
                            movement=m.anchor_links[tls],
                            priority=m.grade,
                            kind="round" if m.roundtrip else "single",
                            stage=m.stage,
                            eta=arrival - now,
                        )
                    )
            for route_tls in _opportunities.route_channel.refresh(
                now, conn, roads, signals, missions, covered, controller.model.config
            ):
                priors.setdefault(route_tls, [])
            for tls in sorted(grouped.keys() | priors.keys()):
                requests = grouped.get(tls, [])
                if tls in pending or not signals.acquire(tls, now) or tls in signals.clearing:
                    continue
                age = now - signals.start[tls]
                if age < signals.min_green:
                    continue
                if not requests:
                    stats["prior_only_cycles"] += 1
                stats["coordination_attempts"] += 1
                lag = 0
                vehicles = []
                for m in requests:
                    _, link, d = covered[m.id]
                    speed = conn.vehicle.getSpeed(m.id)
                    leader = conn.vehicle.getLeader(m.id, 100.0)
                    gap = max(0.0, leader[1]) if leader and leader[0] else 100.0
                    eta = max(0.0, m.anchors[tls] - now) if tls in m.anchors else d / max(2.0, speed)
                    if args.arrival_estimate == "local":
                        eta = local_arrival(d, speed)
                    # Extrapolate the latest measured position to the common
                    # activation time. Keep speed, queue and leader gap at the
                    # last observation until the execution safety check.
                    # nextTLS still designates an upcoming stop line. A stale
                    # kinematic extrapolation may reach it, but cannot assert an entry.
                    vehicles.append(
                        VehicleInput(
                            id=m.id,
                            movement=link,
                            distance=max(1e-3, d - speed * lag),
                            speed=speed,
                            priority=m.grade,
                            kind="round" if m.roundtrip else "single",
                            stage=m.stage,
                            eta=max(0.0, eta - lag),
                            route_version=m.rev,
                            message_age=lag,
                            leader_gap=gap,
                            age=now + lag - m.release,
                        )
                    )
                queues = tuple(
                    sum(conn.lane.getLastStepHaltingNumber(l) for l in lanes)
                    for lanes in signals.movement_lanes[tls]
                )
                future_priors = tuple(
                    replace(prior, eta=max(0.0, prior.eta - lag)) for prior in priors[tls]
                )
                junction = JunctionInput(
                    id=tls,
                    now=now + lag,
                    greens=tuple(signals.greens[tls]),
                    current=signals.active[tls],
                    green_age=age + lag,
                    queues=queues,
                    vehicles=tuple(vehicles),
                    min_green=signals.min_green,
                    max_green=signals.max_green,
                    yellow=signals.yellow,
                    all_red=signals.all_red,
                    priors=future_priors,
                )
                if requests:
                    radio.start(junction, now)
                    continue
                begin = time.perf_counter()
                choice = controller.decide(junction)
                duration = time.perf_counter() - begin
                inference_times.append(duration)
                stats.update(plan_diagnostics(junction, choice))
                if duration + (2 * args.rounds * args.delay if requests else 0) >= 5:
                    stats["deadline_misses"] += 1
                    continue
                pending[tls] = Delivery(
                    now + lag,
                    now,
                    tls,
                    signals.active[tls],
                    {m.id: m.rev for m in requests},
                    {m.id: covered[m.id][1] for m in requests},
                    choice,
                )
        applied_now = set()
        for tls, p in list(pending.items()):
            if now < p.due:
                continue
            del pending[tls]
            if (
                tls in signals.clearing
                or p.initial_phase != signals.active[tls]
                or any(
                    i not in covered or covered[i][:2] != (tls, p.movements[i]) or missions[i].rev != v
                    for i, v in p.versions.items()
                )
            ):
                stats["stale_transactions"] += 1
                continue
            target = p.choice.phase
            if now - signals.start[tls] >= signals.max_green and target == signals.active[tls]:
                target = choose_background(tls, now)
            target = admissible_phase(tls, target, now)
            signals.apply(tls, target, now)
            _opportunities.route_channel.accepted(
                now, signals, missions, covered, p, target, controller.model.config
            )
            applied_now.add(tls)
            if limit is not None and target != p.choice.phase:
                stats["joint_window_invalidated_by_signal_limits"] += 1
                discard_speeds(tls)
                continue
            stats["applied_joint_plans"] += 1
            for ident, accelerations in p.choice.accelerations.items():
                held_speed[ident] = (
                    p.due,
                    p.started + 5,
                    tls,
                    p.movements[ident],
                    p.versions[ident],
                    accelerations,
                )
            if len(traces) < 30:
                traces.append(
                    dict(t=now, tls=tls, vehicles=list(p.versions), phase=target, latency_s=now - p.started)
                )
        # Once a light has been acquired, empty, dropped and expired cycles
        # continue local pressure service. An outstanding transaction waits at most 5 s.
        for tls in signals.active:
            if tls in signals.clearing or tls in radio.active:
                continue
            expired = now - signals.start[tls] >= signals.max_green
            if expired or (now % 5 == 0 and tls not in pending and tls not in applied_now):
                proposed = choose_background(tls, now)
                target = admissible_phase(tls, proposed, now)
                if target != proposed:
                    discard_speeds(tls)
                signals.apply(tls, target, now)
            elif limit is not None and now % 5 == 0 and tls in pending:
                current = signals.active[tls]
                target = admissible_phase(tls, current, now)
                if target != current:
                    del pending[tls]
                    stats["joint_window_invalidated_by_signal_limits"] += 1
                    discard_speeds(tls)
                    signals.apply(tls, target, now)
        _opportunities.observe(conn, signals, missions, covered, now)
        current_speeds = set()
        for ident, (start, expires, tls, mov, version, accels) in list(held_speed.items()):
            offset = now - start
            if (
                ident not in covered
                or covered[ident][:2] != (tls, mov)
                or missions[ident].rev != version
                or now >= expires
                or not 0 <= offset < len(accels)
            ):
                del held_speed[ident]
                continue
            if ident in radio.velocities:
                current_speeds.add(ident)
                continue
            apply_speed(conn, ident, accels[offset])
            current_speeds.add(ident)
            stats["vehicle_speed_commands"] += 1
        for ident in forced - current_speeds:
            if ident in present and missions[ident].stage not in {"done", "handoff"}:
                conn.vehicle.setSpeed(ident, -1)
        forced = current_speeds
        # Observe an actual stop-line entry only if the car starts on the
        # controlled incoming lane for this turn and leaves its edge this tick.
        # This also catches short internal edges traversed in one SUMO step.
        tracked_entries = {}
        for ident, (tls, link, distance) in covered.items():
            if distance > 15 or conn.vehicle.getLaneID(ident) not in signals.movement_lanes[tls][link]:
                continue
            lamp = conn.trafficlight.getRedYellowGreenState(tls)[link]
            tracked_entries[ident] = (conn.vehicle.getRoadID(ident), lamp)
        if red_monitor is not None:
            red_monitor.observe(
                now, {tls: conn.trafficlight.getRedYellowGreenState(tls) for tls in signals.greens}
            )
        radio.before_step(covered, forced)
        conn.simulationStep()
        departed = [v for v in conn.simulation.getDepartedIDList() if v in missions]
        for ident in departed:
            conn.vehicle.setSpeedMode(ident, 31)
        stats["dispatches"] += len(departed)
        if tracked_entries:
            current_ids = set(conn.vehicle.getIDList())
            for ident, (previous_edge, lamp) in tracked_entries.items():
                if ident in current_ids and conn.vehicle.getRoadID(ident) != previous_edge:
                    stats["observed_stop_line_entries"] += 1
                    stats[f"observed_entries_lamp_{lamp}"] += 1
        stats["sumo_collisions_reported"] += conn.simulation.getCollidingVehiclesNumber()
        stats["sumo_teleports"] += conn.simulation.getStartingTeleportNumber()
    for m in mission_list:
        row = asdict(m)
        row.pop("anchors")
        row.pop("anchor_links")
        row["elapsed_s"] = (
            (m.completion if m.completion is not None else args.seconds) - m.release
            if m.release < args.seconds
            else None
        )
        events.append(row)
    return dict(
        network=args.network,
        seed=args.seed,
        seconds=args.seconds,
        routes="cloud rolling on approaching covered TLS",
        traffic_lights=len(signals.greens),
        radios=len(set(roads.radio.values())),
        joint_control_lights=len(signals.active),
        rounds=args.rounds,
        link_delay_s=args.delay,
        packet_loss=args.loss,
        completed=sum(m.completion is not None for m in mission_list),
        phase_switches=signals.switches,
        clearance_hold_s=signals.clearance_holds,
        **({"red_audit": red_monitor.summary()} if red_monitor is not None else {}),
        counts=dict(stats),
        inference_p95_ms=(
            1000 * sorted(inference_times)[max(0, math.ceil(0.95 * len(inference_times)) - 1)]
            if inference_times
            else None
        ),
        missions=events,
        first_applied_plans=traces,
    )


def make_cloud(net, conn, signals=None, forecast="native"):
    from .cloud import (
        PlanningRequest,
        RoadNetwork,
        RoutingConfig,
        SpaceTimeRouter,
        TrafficSnapshot,
    )

    network = RoadNetwork.from_sumo(net, vehicle_class="emergency")
    planner = SpaceTimeRouter(network, RoutingConfig(time_step=1, horizon=3600))
    reference = {}
    for tls in conn.trafficlight.getIDList():
        current = conn.trafficlight.getProgram(tls)
        logics = conn.trafficlight.getAllProgramLogics(tls)
        native = next((l for l in logics if l.programID == current), logics[0])
        reference[tls] = [(max(1, int(p.duration)), p.state) for p in native.phases]
    # In this runner cloud backhaul snapshots arrive without delay. Only the
    # RSU/vehicle exchange is subject to --delay and --loss.
    snapshot_time = None
    snapshot = None

    def plan(mission, current, dest, now, pos, install=False, departure=None):
        nonlocal snapshot_time, snapshot
        flexible = forecast == "flexible" and not (
            mission.stage in ("service", "return") and not mission.roundtrip
        )
        if snapshot_time != (now, flexible):
            link_queues = defaultdict(int)
            moving_speeds = defaultdict(list)
            for ident in conn.vehicle.getIDList():
                speed = conn.vehicle.getSpeed(ident)
                if speed < 0.1 and not conn.vehicle.isStoppedParking(ident):
                    link_queues[conn.vehicle.getLaneID(ident)] += 1
                elif speed >= 1.0:
                    eid = conn.vehicle.getRoadID(ident)
                    if eid in network.edges:
                        moving_speeds[eid].append(speed)
            travel_times = {
                eid: network.edges[eid].length / (sum(speeds) / len(speeds))
                for eid, speeds in moving_speeds.items()
            }
            schedules = {}
            earliest = {}
            for i, phases in reference.items():
                state = conn.trafficlight.getRedYellowGreenState(i)
                remaining = conn.trafficlight.getNextSwitch(i) - now
                offset = 0
                if signals is not None and i in signals.active:
                    if i in signals.clearing:
                        start, target = signals.clearing[i]
                        offset = max(1, start + signals.yellow + signals.all_red - now)
                        state = signals.greens[i][target]
                        age = 0
                    else:
                        age = now - signals.start[i]
                    native = next(
                        (length for length, lamps in phases if lamps.replace("s", "r") == state),
                        signals.min_green,
                    )
                    remaining = max(
                        1, min(signals.max_green - age, max(signals.min_green - age, native - age))
                    )
                    if flexible:
                        wait = max(0, signals.min_green - age) + signals.yellow + signals.all_red + 5
                        earliest[i] = [now + offset + (0 if lamp in "Gg" else wait) for lamp in state]
                schedules[i] = service_forecast(phases, state, remaining, now + offset, 300 - offset)
            windows = {}
            for mid, mv in network.movements.items():
                schedule = schedules.get(mv.tls_id, ())
                if mv.link_index is None or not 0 <= mv.link_index < len(schedule):
                    continue
                intervals = schedule[mv.link_index]
                if mv.tls_id in earliest and intervals:
                    # Forecast the first legally adjustable service for this turn;
                    # resource reservations and observed queues still delay entry.
                    intervals = ((earliest[mv.tls_id][mv.link_index], now + 300),)
                predicted = discharge_windows(intervals, 2 * link_queues[mv.from_lane])
                # At the forecast boundary the signal is unknown. Permit a
                # tentative future turn; it will be replanned at the next RSU.
                windows[mid] = predicted + ((now + 300, now + 3601),)
            snapshot = TrafficSnapshot(
                generated_at=now, received_at=now, edge_travel_times=travel_times, movement_windows=windows
            )
            snapshot_time = (now, flexible)
        stage = "return" if mission.stage in ("return", "service") else "outbound"
        target = mission.home_pos if stage == "return" else mission.scene_pos
        first_lane = (
            conn.vehicle.getLaneID(mission.id)
            if install
            else f"{current}_{mission.scene_lane if stage == 'return' else mission.home_lane}"
        )
        last_lane = f"{dest}_{mission.home_lane if stage == 'return' else mission.scene_lane}"
        request = PlanningRequest(
            task_id=mission.id,
            current_edge=current,
            target_edge=dest,
            start_time=now if departure is None else departure,
            priority=mission.grade,
            stage=stage,
            current_position=pos,
            target_position=target,
            current_lane=first_lane,
            target_lane=last_lane,
            task_type="roundtrip" if mission.roundtrip else "single",
            max_speed=12.0,
        )

        def install_route(candidate):
            conn.vehicle.setRoute(mission.id, list(candidate.edges))

        route = planner.plan(request, snapshot, accept=install_route if install else None)
        edges = list(route.edges)
        mission.anchors = {}
        mission.anchor_links = {}
        if stage == "return" and not mission.roundtrip:
            # An ordinary repositioning leg receives a route but no priority slots.
            planner.cancel(mission.id)
        else:
            for r in route.reservations:
                if r.tls_id and r.tls_id not in mission.anchors:
                    mission.anchors[r.tls_id] = r.start
                    mission.anchor_links[r.tls_id] = r.link_index
        mission.rev += 1
        return edges

    return planner, plan
