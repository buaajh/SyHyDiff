"""Return speed control to SUMO when a task vehicle reappears after teleportation."""

import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


@contextmanager
def install_speed_handoff(dest):
    from traci._vehicle import VehicleDomain

    from .native_spawn_ls import SpawnConnection

    dest = Path(dest)
    case = json.loads((dest / "case.json").read_text(encoding="utf-8"))
    tasks = {m["id"] for m in case["missions"]}
    controlled, pending, reappearing = set(), set(), set()
    handoffs = []
    raw_speed, raw_step = VehicleDomain.setSpeed, SpawnConnection.simulationStep

    def set_speed(domain, vehID, speed):
        result = raw_speed(domain, vehID, speed)
        if vehID in tasks:
            if speed < 0:
                controlled.discard(vehID)
                pending.discard(vehID)
                reappearing.discard(vehID)
            else:
                controlled.add(vehID)
        return result

    def step(view):
        result = raw_step(view)
        if controlled or pending:
            pending.update(controlled.intersection(view.simulation.getStartingTeleportIDList()))
            arrived = set(view.simulation.getArrivedIDList())
            controlled.difference_update(arrived)
            pending.difference_update(arrived)
            reappearing.difference_update(arrived)
            if pending:
                reappearing.update(pending.intersection(view.simulation.getEndingTeleportIDList()))
                for veh_id in sorted(reappearing.intersection(view.vehicle.getIDList())):
                    view.vehicle.setSpeed(veh_id, -1)
                    handoffs.append(
                        {"task": veh_id, "time": view.simulation.getTime() - case["clock_start"]}
                    )
        return result

    with (
        patch.object(VehicleDomain, "setSpeed", set_speed),
        patch.object(SpawnConnection, "simulationStep", step),
    ):
        yield
    (dest / "speed_handoff.json").write_text(json.dumps({"handoffs": handoffs}), encoding="utf-8")
