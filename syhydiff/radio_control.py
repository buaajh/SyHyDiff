"""Bind the registered adaptive controller to the per-packet RSU/vehicle clock."""

import json
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from .radio_packets import RadioPackets, capture_intents, tick


@dataclass
class Request:
    tx: object
    observation: object
    due: int
    cycle: int
    versions: dict
    movements: dict
    choice: object = None
    intents: object = None
    inference_s: float = 0.0


class RadioControl:
    def __init__(self, case):
        self.t0 = case["clock_start"]
        self.link = RadioPackets(case["seed"], network=case["network"], delay_s=0.1, loss=0.01)
        self.active = {}
        self.transitions = {}
        self.velocities = {}

    def bind(
        self,
        conn,
        roads,
        signals,
        missions,
        controller,
        args,
        background,
        admissible,
        opportunities,
        held,
        stats,
        durations,
        traces,
    ):
        self.conn, self.roads, self.signals, self.missions = conn, roads, signals, missions
        self.controller, self.args = controller, args
        self.background, self.admissible, self.guard = background, admissible, opportunities
        self.held, self.stats, self.durations, self.traces = held, stats, durations, traces

    def start(self, junction, cycle):
        tls = junction.id
        if tls in self.active:
            raise RuntimeError(f"Overlapping wireless transaction at {tls}")
        versions = {v.id: v.route_version for v in junction.vehicles}
        movements = {v.id: v.movement for v in junction.vehicles}
        absolute = self.t0 + cycle
        tx = self.link.begin(tls, versions, absolute)
        due = self.link.send(tx, "initial_upload", versions, absolute)
        self.active[tls] = Request(tx, junction, tick(due), cycle, versions, movements)

    def before_step(self, covered, forced):
        self.covered, self.forced = covered, forced

    def live(self, req):
        from .sumo_run import first_signal

        present = set(self.conn.vehicle.getIDList())
        result = {}
        for ident, version in req.versions.items():
            m = self.missions[ident]
            if (
                ident not in present
                or not m.priority
                or m.rev != version
                or self.conn.vehicle.isStoppedParking(ident)
            ):
                continue
            found = first_signal(self.conn, self.roads, ident, self.args.radius)
            if found and found[:2] == (req.observation.id, req.movements[ident]):
                result[ident] = found
        return result

    def send(self, req, kind, ids, absolute):
        req.due = tick(self.link.send(req.tx, kind, ids, absolute))

    def poll(self, local_tick):
        absolute_tick = tick(self.t0) + local_tick
        absolute = absolute_tick / 10.0
        local = local_tick / 10.0
        self.tick_transitions(local_tick)
        for tls, req in tuple(self.active.items()):
            if req.due != absolute_tick:
                continue
            if not self.link.receive(req.tx, absolute):
                self.stats["dropped_transactions"] += 1
                self.fallback(tls, req.cycle, local)
                del self.active[tls]
                continue
            stage = req.tx.last_kind
            if stage == "initial_upload":
                eligible = self.live(req)
                if (
                    len(eligible) != len(req.versions)
                    or tls in self.signals.clearing
                    or self.signals.active[tls] != req.observation.current
                ):
                    self.close(req, absolute, "stale")
                    self.fallback(tls, req.cycle, local)
                    continue
                # The observation is the transmitted snapshot. Retain its plan-bin origin
                # for the route handoff, while exposing the actual age of the upload.
                age = (absolute_tick - req.tx.record["start_tick"]) / 10.0
                vehicles = tuple(replace(v, message_age=age) for v in req.observation.vehicles)
                obs = replace(req.observation, vehicles=vehicles)
                begin = perf_counter()
                with capture_intents() as intents:
                    req.choice = self.controller.decide(obs)
                req.inference_s = perf_counter() - begin
                req.intents = intents
                self.durations.append(req.inference_s)
                from .controller import plan_diagnostics

                self.stats.update(plan_diagnostics(obs, req.choice))
                self.send(req, "initial_window", req.versions, absolute)
            elif stage == "initial_window" and req.intents.reports:
                self.send(req, "report", req.intents.reports, absolute)
            elif stage == "report" and req.intents.updates:
                self.send(req, "window_update", req.intents.updates, absolute)
            else:
                self.commit(req, absolute, local, local_tick)
        self.tick_velocities(local_tick)

    def close(self, req, absolute, status):
        self.link.finish(req.tx, absolute, status=status)
        del self.active[req.observation.id]
        if status == "stale":
            self.stats["stale_transactions"] += 1

    def apply_phase(self, tls, target, local):
        self.signals.apply(tls, target, local)
        if tls in self.signals.clearing:
            start, phase = self.signals.clearing[tls]
            if start == local and tick(local) % 10:
                self.transitions[tls] = (tick(local), phase)

    def tick_transitions(self, local_tick):
        # Native integer-time ticks continue to handle every ordinary switch. A switch
        # requested on a radio arrival has its yellow and all-red boundaries off-grid.
        for tls, (start, target) in tuple(self.transitions.items()):
            elapsed = local_tick - start
            state = self.signals.greens[tls][target]
            if elapsed == tick(self.signals.yellow):
                self.conn.trafficlight.setRedYellowGreenState(tls, "r" * len(state))
            if elapsed == tick(self.signals.yellow + self.signals.all_red):
                self.conn.trafficlight.setRedYellowGreenState(tls, state)
                self.signals.active[tls] = target
                self.signals.start[tls] = local_tick / 10.0
                del self.signals.clearing[tls], self.transitions[tls]

    def fallback(self, tls, cycle, local):
        if tls not in self.signals.clearing:
            target = self.admissible(tls, self.background(tls, cycle), cycle)
            self.apply_phase(tls, target, local)

    def commit(self, req, absolute, local, local_tick):
        from .sumo_run import Delivery, apply_speed

        tls = req.observation.id
        live = self.live(req)
        if (
            tls in self.signals.clearing
            or self.signals.active[tls] != req.observation.current
            or len(live) != len(req.versions)
        ):
            self.close(req, absolute, "stale")
            self.fallback(tls, req.cycle, local)
            return
        if req.inference_s + local - req.cycle >= 5:
            self.stats["deadline_misses"] += 1
            self.close(req, absolute, "deadline")
            self.fallback(tls, req.cycle, local)
            return
        target = req.choice.phase
        if local - self.signals.start[tls] >= self.signals.max_green and target == self.signals.active[tls]:
            target = self.background(tls, req.cycle)
        target = self.admissible(tls, target, req.cycle)
        self.apply_phase(tls, target, local)
        delivery = Delivery(
            local, req.cycle, tls, req.observation.current, req.versions, req.movements, req.choice
        )
        # Cached latent tokens and plan bins use their *generation* epoch. Publication is
        # called here, only after radio delivery, before the next control cycle.
        self.guard.route_channel.accepted(
            req.cycle, self.signals, self.missions, live, delivery, target, self.controller.model.config
        )
        if target != req.choice.phase:
            self.stats["joint_window_invalidated_by_signal_limits"] += 1
            self.close(req, absolute, "invalidated")
            return
        self.stats["applied_joint_plans"] += 1
        for ident, actions in req.choice.accelerations.items():
            self.held[ident] = (
                local,
                req.cycle + 5,
                tls,
                req.movements[ident],
                req.versions[ident],
                actions,
            )
            self.velocities[ident] = local_tick
            apply_speed(self.conn, ident, actions[0])
            self.forced.add(ident)
            self.stats["vehicle_speed_commands"] += 1
        if len(self.traces) < 30:
            self.traces.append(
                dict(
                    t=local,
                    tls=tls,
                    vehicles=list(req.versions),
                    phase=target,
                    latency_s=(tick(local) - tick(req.cycle)) / 10.0,
                )
            )
        self.close(req, absolute, "applied")

    def tick_velocities(self, local_tick):
        from .sumo_run import apply_speed, first_signal

        for ident, start in tuple(self.velocities.items()):
            plan = self.held.get(ident)
            if plan is None or tick(plan[0]) != start:
                del self.velocities[ident]
                continue
            elapsed = local_tick - start
            if elapsed <= 0 or elapsed % 10:
                continue
            _, expires, tls, movement, version, actions = plan
            offset = elapsed // 10
            present = ident in self.conn.vehicle.getIDList()
            live = first_signal(self.conn, self.roads, ident, self.args.radius) if present else None
            if (
                local_tick >= tick(expires)
                or offset >= len(actions)
                or not live
                or live[:2] != (tls, movement)
                or self.missions[ident].rev != version
            ):
                if present:
                    self.conn.vehicle.setSpeed(ident, -1)
                self.forced.discard(ident)
                del self.held[ident], self.velocities[ident]
                continue
            apply_speed(self.conn, ident, actions[offset])
            self.stats["vehicle_speed_commands"] += 1


@contextmanager
def install(dest):
    from .substep_engine import _Clock

    dest = Path(dest)
    radio = RadioControl(json.loads((dest / "case.json").read_text(encoding="utf-8")))
    original_begin = _Clock.begin

    def begin(clock, case):
        original_begin(clock, case)
        raw_step = clock.raw_step

        def advance():
            output = raw_step()
            if radio.active or radio.transitions or radio.velocities:
                radio.poll(clock.physical_steps + 1)
            return output

        clock.raw_step = advance

    with patch.object(_Clock, "begin", begin):
        yield radio
    radio.link.write(dest)
    path = dest / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    result.update(link_delay_s=radio.link.delay_s, packet_loss=radio.link.loss)
    result["settings"].update(delay=radio.link.delay_s, loss=radio.link.loss)
    result["counts"].update(
        radio_packets=radio.link.counts["sent"], dropped_transactions=radio.link.counts.get("dropped", 0)
    )
    result["counts"].pop("reserved_radio_packets", None)
    temp = path.with_suffix(".radio.tmp")
    temp.write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    temp.replace(path)
