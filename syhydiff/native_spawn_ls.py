"""Attach the emergency departure protocol to SyHyDiff while preserving its controller."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch


class DepartureEvents:
    """Present forced departures alongside ordinary SUMO departures to the existing controller."""

    def __init__(self, simulation):
        self.simulation = simulation
        self.forced = ()

    def __getattr__(self, name):
        return getattr(self.simulation, name)

    def getDepartedIDList(self):
        return tuple(dict.fromkeys((*self.simulation.getDepartedIDList(), *self.forced)))

    def getDepartedNumber(self):
        return len(self.getDepartedIDList())


class SpawnConnection:
    def __init__(self, connection, spawn):
        self.connection = connection
        self.spawn = spawn
        self.simulation = DepartureEvents(connection.simulation)

    def __getattr__(self, name):
        return getattr(self.connection, name)

    def simulationStep(self):
        self.spawn.before_step()
        value = self.connection.simulationStep()
        self.simulation.forced = tuple(self.spawn.after_step())
        return value


def execute_direct(
    execute, conn, args, info, roads, controller, router, cloud, mission_list, *rest, **kwargs
):
    from .native_inputs import MISSION_FIELDS
    from .native_joint import Domain
    from .native_spawn import PreparationYieldSpawn

    # NativeJoint localizes vehicle.add(depart=...) for Ingolstadt. Placement and
    # the due-time check must use the underlying absolute SUMO clock.
    raw = conn.domain if isinstance(conn, Domain) else conn
    missions = [{k: getattr(m, k) for k in MISSION_FIELDS} for m in mission_list]
    spawn = PreparationYieldSpawn(raw, missions, clock_start=raw.simulation.getTime())
    view = SpawnConnection(conn, spawn)
    result = execute(view, args, info, roads, controller, router, cloud, mission_list, *rest, **kwargs)
    result["immediate_spawn"] = spawn.summary()
    return result


@contextmanager
def direct_spawn():
    """Deploy missions at their bases without changing background traffic inputs."""
    from . import sumo_run

    with patch.object(sumo_run, "_execute", partial(execute_direct, sumo_run._execute)):
        yield
