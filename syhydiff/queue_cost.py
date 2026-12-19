"""Price persistent approach queues in the existing cloud routing snapshot."""

import json
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch


class View:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)


class QueuedObservations(View):
    """Reuse the stopped-vehicle lane reads already made by make_cloud."""

    def __init__(self, vehicle):
        super().__init__(vehicle)
        self.lanes = {}
        self.last_stationary = None

    def getIDList(self):
        self.lanes.clear()
        self.last_stationary = None
        return self.original.getIDList()

    def getSpeed(self, vehicle):
        speed = self.original.getSpeed(vehicle)
        self.last_stationary = vehicle if 0 <= speed < 0.1 else None
        return speed

    def getLaneID(self, vehicle):
        lane = self.original.getLaneID(vehicle)
        if vehicle == self.last_stationary:
            self.lanes[vehicle] = lane
            self.last_stationary = None
        return lane


class QueueHistory:
    def __init__(self):
        self.past = {}
        self.last = None
        self.report = {}

    def update(self, now, lanes):
        if self.last == now:
            return self.report
        by_lane = defaultdict(list)
        recent = self.last is not None and 0 < now - self.last <= 120
        current = {}
        for vehicle, lane in lanes.items():
            old_lane, since = self.past.get(vehicle, (None, now))
            since = since if recent and old_lane == lane else now
            current[vehicle] = (lane, since)
            by_lane[lane].append(min(45.0, now - since))
        self.past, self.last = current, now
        # The elapsed time is evidence of repeated observations. The car may
        # have moved between reports, so this is a capped estimate.
        self.report = {lane: (len(ages), sum(ages) / len(ages)) for lane, ages in by_lane.items()}
        return self.report


def adjusted_snapshot(snapshot, network, report):
    """Use a queue delay floor, crediting delay already in the cloud snapshot."""
    extras = {}
    for lane, (count, age) in report.items():
        if count < 2 and age < 8.0:
            continue
        for movement in network.outgoing.get(lane, ()):
            # At signals, the planner already shifts entry windows to account
            # for a queue at snapshot time. Price only observed persistence.
            if movement.tls_id:
                if age < 8.0:
                    continue
                floor = min(30.0, 0.45 * age)
            else:
                floor = min(60.0, 1.8 * count + 0.7 * age)
            edge_delay = snapshot.edge_queue_delays.get(movement.from_edge, 0.0)
            base = snapshot.movement_queue_delays.get(movement.id, 0.0)
            # Slow rolling travel on the approach already accounts for some
            # time above free flow, including low speeds near an unsignaled stop.
            edge = network.edges[movement.from_edge]
            free = edge.length / min(12.0, edge.speed)
            rolling = max(0.0, snapshot.edge_travel_times.get(edge.id, free) - free)
            delay = max(0.0, floor - edge_delay - rolling)
            if delay > base:
                extras[movement.id] = delay
    if not extras:
        return snapshot
    return replace(snapshot, movement_queue_delays={**snapshot.movement_queue_delays, **extras})


@contextmanager
def install_cloud(dest):
    from . import sumo_run

    first_release = min(
        m["release"] for m in json.loads((dest / "case.json").read_text(encoding="utf8"))["missions"]
    )
    original_factory = sumo_run.make_cloud

    def factory(net, conn, signals=None, forecast="native"):
        view = View(conn)
        view.vehicle = QueuedObservations(conn.vehicle)
        history = QueueHistory()
        router, run = original_factory(net, view, signals, forecast)
        base_plan = router.plan
        previous = adjusted = None

        def plan(request, snapshot, *, accept=None):
            nonlocal previous, adjusted
            if request.effective_priority == 0 or snapshot.generated_at < first_release:
                return base_plan(request, snapshot, accept=accept)
            if previous is not snapshot:
                report = history.update(snapshot.generated_at, view.vehicle.lanes)
                adjusted = adjusted_snapshot(snapshot, router.network, report)
                previous = snapshot
            return base_plan(request, adjusted, accept=accept)

        router.plan = plan
        return router, run

    with patch.object(sumo_run, "make_cloud", factory):
        yield
