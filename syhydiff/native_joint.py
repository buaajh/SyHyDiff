"""Execute one SyHyDiff simulation with the native traffic and the selected mission table."""

import json
from types import SimpleNamespace

from .native_inputs import ROOT, checksum, prepare_command


class Domain:
    def __init__(self, domain):
        self.domain = domain

    def __getattr__(self, name):
        return getattr(self.domain, name)


class LocalVehicleClock(Domain):
    def __init__(self, domain, start):
        super().__init__(domain)
        self.start = start
        self.added = []

    def add(self, vehID, routeID, **options):
        options["depart"] = str(self.start + int(options["depart"]))
        result = self.domain.add(vehID, routeID, **options)
        self.added.append(vehID)
        return result


class LocalLightClock(Domain):
    def __init__(self, domain, start):
        super().__init__(domain)
        self.start = start

    def getNextSwitch(self, tls):
        return self.domain.getNextSwitch(tls) - self.start


def run(case, out, checkpoint, load_model):
    import traci

    from .native_response import EarlyDischargeController
    from .native_signals import ConflictAwareSignals
    from .sumo_run import Mission, RoadData, _execute, make_cloud

    network, seed = case["network"], case["seed"]
    info = json.loads((ROOT / "configs" / f"{network}.json").read_bytes())
    settings = dict(min_green=5, max_green=60, yellow=3, all_red=1)
    command = prepare_command(case, out)
    command.extend(["--collision-output", str(out / "collisions.xml")])
    settings.update(
        network=network,
        seed=seed,
        seconds=case["seconds"],
        tasks=len(case["missions"]),
        radius=100.0,
        audit_red=120,
        max_red=120,
        arrival_estimate="local",
        routing_forecast="flexible",
        guidance=0.25,
        samples=3,
        rounds=2,
        delay=0.0,
        loss=0.0,
        controller="diffusion",
    )
    args = SimpleNamespace(**settings)
    missions = [Mission(**row) for row in case["missions"]]
    controller = EarlyDischargeController(
        load_model(checkpoint, seed),
        rounds=args.rounds,
        guidance_scale=args.guidance,
        seed=seed,
        project_vehicle=True,
        samples=args.samples,
    )
    traci.start(command)
    try:
        version = traci.getVersion()[1]
        if "1.27.1" not in version or traci.simulation.getTime() != case["clock_start"]:
            raise ValueError(f"Expected SUMO 1.27.1 and the native start time. Got {version}")
        local = Domain(traci)
        local.vehicle = LocalVehicleClock(traci.vehicle, case["clock_start"])
        local.trafficlight = LocalLightClock(traci.trafficlight, case["clock_start"])
        net = out / "scenario" / case["netfile"]
        roads = RoadData(net, info, network)
        signals = ConflictAwareSignals(
            local, roads, net, args.min_green, args.max_green, args.yellow, args.all_red
        )
        router, cloud = make_cloud(net, local, signals, forecast=args.routing_forecast)
        result = _execute(local, args, info, roads, controller, router, cloud, missions, signals=signals)
        if traci.simulation.getTime() != case["clock_start"] + args.seconds:
            raise ValueError("Native traffic clock did not reach the expected end")
        result["registered_mission_ids"] = local.vehicle.added
        result["pending_mission_ids_at_end"] = sorted(
            set(traci.simulation.getPendingVehicles()) & set(local.vehicle.added)
        )
    finally:
        traci.close()
    result.update({k: v for k, v in case.items() if k != "missions"})
    settings.update(
        target_conflict_clearance=False, queue_discharge_advance=True, persistent_route_queue_cost=True
    )
    result.update(
        controller="SyHyDiff",
        checkpoint_sha256=checksum(checkpoint),
        sumo_version=version,
        settings=settings,
    )
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
