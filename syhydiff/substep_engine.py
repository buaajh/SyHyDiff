"""Run one-second decisions on the 0.1 s SUMO clock."""

import json
from contextlib import ExitStack, contextmanager
from functools import partial
from math import isclose
from pathlib import Path
from unittest.mock import patch

STEP_S = 0.1
SUBSTEPS = 10
CONTROL_S = 1.0

# SUMO publishes these events only for the most recently completed physics step.
# A single simulationStep(target) would lose the intervening nine samples.
EVENTS = (
    ("Loaded", "LOADED_VEHICLES_IDS"),
    ("Departed", "DEPARTED_VEHICLES_IDS"),
    ("Arrived", "ARRIVED_VEHICLES_IDS"),
    ("StartingTeleport", "TELEPORT_STARTING_VEHICLES_IDS"),
    ("EndingTeleport", "TELEPORT_ENDING_VEHICLES_IDS"),
    ("CollidingVehicles", "COLLIDING_VEHICLES_IDS"),
)


class _Clock:
    def __init__(self, traci):
        self.sim = traci.simulation
        self.raw_step = traci.simulationStep
        constants = traci.constants
        self.time_var = constants.VAR_TIME
        self.collision_count_var = constants.VAR_COLLIDING_VEHICLES_NUMBER
        self.events = {name: getattr(constants, "VAR_" + constant) for name, constant in EVENTS}
        self.start_s = None
        self.end_s = None
        self.physical_steps = 0
        self.controller_ticks = 0
        self.last_tick = {name: [] for name in self.events}
        self.total = dict.fromkeys(self.events, 0)
        self.collision_count = 0
        self.task_events = []
        self.expected_ticks = 0
        self.tasks = set()

    def begin(self, case):
        dt = self.sim.getDeltaT()
        self.start_s = self.end_s = self.sim.getTime()
        self.expected_ticks = case["seconds"]
        self.tasks = {m["id"] for m in case["missions"]}
        if not isclose(dt, STEP_S, rel_tol=0, abs_tol=1e-9) or self.start_s != case["clock_start"]:
            raise RuntimeError(f"Unexpected SUMO clock at start: t={self.start_s}, deltaT={dt}")
        self.sim.subscribe((self.time_var, self.collision_count_var, *self.events.values()))

    def tick(self):
        if self.start_s is None or self.controller_ticks >= self.expected_ticks:
            raise RuntimeError("Unexpected controller tick outside the registered episode")
        self.last_tick = {name: [] for name in self.events}
        self.collision_count = 0
        for _ in range(SUBSTEPS):
            self.raw_step()
            values = self.sim.getSubscriptionResults()
            self.physical_steps += 1
            self.end_s = values[self.time_var]
            expected = self.start_s + self.physical_steps * STEP_S
            if not isclose(self.end_s, expected, rel_tol=0, abs_tol=1e-7):
                raise RuntimeError(f"Unexpected physics time: t={self.end_s}, expected={expected}")
            self.collision_count += values[self.collision_count_var]
            for name, key in self.events.items():
                ids = values[key]
                if ids:
                    self.last_tick[name].extend(ids)
                    self.total[name] += len(ids)
                    if name != "Loaded":
                        for ident in sorted(self.tasks.intersection(ids)):
                            self.task_events.append(dict(task=ident, event=name, observed_at_s=self.end_s))
        self.controller_ticks += 1

    def event_ids(self, name):
        return tuple(self.last_tick[name])

    def event_count(self, name):
        if name == "CollidingVehicles":
            return self.collision_count
        return len(self.last_tick[name])

    def summary(self):
        if (
            self.start_s is None
            or self.controller_ticks != self.expected_ticks
            or self.physical_steps != self.expected_ticks * SUBSTEPS
            or self.end_s != self.start_s + self.expected_ticks
        ):
            raise RuntimeError(
                f"Incomplete physics episode: {self.controller_ticks} ticks, {self.physical_steps} steps"
            )
        return dict(
            step_s=STEP_S,
            controller_interval_s=CONTROL_S,
            start_s=self.start_s,
            end_s=self.end_s,
            physical_steps=self.physical_steps,
            controller_ticks=self.controller_ticks,
            event_id_counts=self.total,
            task_physics_events=self.task_events,
        )


@contextmanager
def install(dest):
    """Advance SUMO in substeps and collect events between controller ticks."""
    import traci

    from . import native_joint
    from .native_spawn import PreparationYieldSpawn

    clock = _Clock(traci)
    prepare_command = native_joint.prepare_command
    raw_start = traci.start
    prepare_lane = PreparationYieldSpawn._prepare_lane
    case = None

    def command_for_case(spec, out):
        nonlocal case
        case = spec
        command = prepare_command(spec, out)
        idx = command.index("--step-length") + 1
        if float(command[idx]) != CONTROL_S:
            raise ValueError("Expected the one-second controller interval")
        command[idx] = str(STEP_S)
        return command

    def start(*args, **kwargs):
        result = raw_start(*args, **kwargs)
        try:
            clock.begin(case)
        except Exception:
            traci.close()
            raise
        return result

    def prepare_for_controller_period(spawn, lane, windows, now, dt):
        # This speed request is held from before_step to after_step, one full
        # policy tick.
        return prepare_lane(spawn, lane, windows, now, CONTROL_S)

    with ExitStack() as scope:
        scope.enter_context(patch.object(native_joint, "prepare_command", command_for_case))
        scope.enter_context(patch.object(traci, "start", start))
        scope.enter_context(patch.object(traci, "simulationStep", clock.tick))
        scope.enter_context(
            patch.object(PreparationYieldSpawn, "_prepare_lane", prepare_for_controller_period)
        )
        for name in clock.events:
            scope.enter_context(patch.object(clock.sim, f"get{name}IDList", partial(clock.event_ids, name)))
            scope.enter_context(
                patch.object(clock.sim, f"get{name}Number", partial(clock.event_count, name))
            )
        yield
    Path(dest, "physical_clock.json").write_text(
        json.dumps(clock.summary(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
