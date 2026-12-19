"""Deploy each emergency vehicle at its registered base after dispatch preparation."""

from collections import defaultdict
from math import isclose


def batch_position(base, lane_length, length, gap, reserved):
    """Separate simultaneous task vehicles on a lane, preferring the upstream slot."""
    if not reserved:
        return base
    candidates = {base}
    for front, peer_length, peer_gap in reserved:
        candidates.update((front - peer_length - gap, front + length + peer_gap))
    for pos in sorted(candidates, key=lambda p: (abs(p - base), p)):
        if not 0 <= pos <= lane_length:
            continue
        if all(
            pos <= front - peer_length - gap + 1e-6 or pos >= front + length + peer_gap - 1e-6
            for front, peer_length, peer_gap in reserved
        ):
            return pos
    # A base lane too short to stage the full batch still dispatches at the base.
    return base


class ImmediateSpawn:
    def __init__(self, connection, tasks, *, clock_start=0):
        self.conn = connection
        self.clock_start = clock_start
        self.due = defaultdict(list)
        self.expected = len(tasks)
        if len({t["id"] for t in tasks}) != self.expected:
            raise ValueError("Duplicate emergency task ID")
        for task in tasks:
            self.due[clock_start + task["release"] + 5].append(task)
        self.current = ()
        self.records = []

    def before_step(self):
        if self.current:
            raise RuntimeError("A departure batch still awaits its step notification")
        if not self.due:
            return ()
        now = self.conn.simulation.getTime()
        if min(self.due) < now:
            raise RuntimeError("Missed a scheduled emergency departure")
        due = sorted(self.due.pop(now, ()), key=lambda t: (t["grade"] != "H", t["id"]))
        reserved = defaultdict(list)
        vehicle = self.conn.vehicle
        for task in due:
            ident = task["id"]
            lane = f"{task['home']}_{task['home_lane']}"
            base = task["home_pos"]
            length, gap = vehicle.getLength(ident), vehicle.getMinGap(ident)
            pos = batch_position(base, self.conn.lane.getLength(lane), length, gap, reserved[lane])
            route, stops = vehicle.getRoute(ident), vehicle.getStops(ident)
            vehicle.moveTo(ident, lane, pos)
            actual = vehicle.getLanePosition(ident)
            departed = vehicle.getDeparture(ident)
            if (
                not route
                or route[0] != task["home"]
                or vehicle.getLaneID(ident) != lane
                or not isclose(actual, pos, abs_tol=1e-5)
                or departed != now
            ):
                raise RuntimeError(f"Unexpected fixed-base departure for {ident}")
            if route != vehicle.getRoute(ident) or [vars(s) for s in stops] != [
                vars(s) for s in vehicle.getStops(ident)
            ]:
                raise RuntimeError(f"Fixed-base departure changed the route or parking stops of {ident}")
            shared_slot = any(
                not (pos <= front - peer_length - gap + 1e-6 or pos >= front + length + peer_gap - 1e-6)
                for front, peer_length, peer_gap in reserved[lane]
            )
            reserved[lane].append((actual, length, gap))
            self.records.append(
                dict(
                    id=ident,
                    due=now,
                    depart=departed,
                    local_depart=now - self.clock_start,
                    base_lane=lane,
                    actual_lane=lane,
                    base_position_m=base,
                    actual_position_m=actual,
                    offset_m=actual - base,
                    same_batch_shared_slot=shared_slot,
                    route_and_stops_preserved=True,
                )
            )
        self.current = tuple(t["id"] for t in due)
        return self.current

    def after_step(self):
        departed, self.current = self.current, ()
        return departed

    def summary(self):
        return dict(
            protocol="fixed_base",
            requested=self.expected,
            spawned=len(self.records),
            same_batch_offsets=sum(abs(r["offset_m"]) > 1e-5 for r in self.records),
            max_abs_offset_m=max((abs(r["offset_m"]) for r in self.records), default=0.0),
            same_batch_shared_slots=sum(r["same_batch_shared_slot"] for r in self.records),
            records=list(self.records),
        )


class PreparationYieldSpawn(ImmediateSpawn):
    """Let approaching traffic reserve the base exit during dispatch preparation."""

    protocol = "fixed_base_yield"
    preparation_seconds = 5

    def __init__(self, connection, tasks, *, clock_start=0):
        super().__init__(connection, tasks, clock_start=clock_start)
        self.task_ids = {task["id"] for task in tasks}
        self.layouts = {}
        self.audit = {
            ident: dict(release_occupants=[], spawn_occupants=[], yielded_vehicles=set())
            for ident in self.task_ids
        }
        self.controlled = set()

    def _layout(self, due):
        """Match the fixed-base positions, including offsets for a simultaneous batch."""
        if due not in self.layouts:
            reserved = defaultdict(list)
            layout = []
            for task in sorted(self.due[due], key=lambda t: (t["grade"] != "H", t["id"])):
                ident = task["id"]
                lane = f"{task['home']}_{task['home_lane']}"
                length = self.conn.vehicle.getLength(ident)
                gap = self.conn.vehicle.getMinGap(ident)
                pos = batch_position(
                    task["home_pos"], self.conn.lane.getLength(lane), length, gap, reserved[lane]
                )
                reserved[lane].append((pos, length, gap))
                layout.append((lane, ident, pos - length, pos))
            self.layouts[due] = layout
        return self.layouts[due]

    def _braking_target(self, ident, distance, dt):
        vehicle = self.conn.vehicle
        speed = vehicle.getSpeed(ident)
        gap = max(0.0, distance - vehicle.getMinGap(ident))
        safe_speed = vehicle.getStopSpeed(ident, speed, gap)
        if safe_speed >= speed + vehicle.getAccel(ident) * dt - 1e-6:
            return None
        # Keep normal braking limits. A vehicle already too close may still enter the exit.
        return max(0.0, speed - vehicle.getDecel(ident) * dt, min(speed, safe_speed))

    def _prepare_lane(self, lane, windows, now, dt):
        vehicle = self.conn.vehicle
        traffic = []
        for ident in self.conn.lane.getLastStepVehicleIDs(lane):
            if vehicle.getLaneID(ident) == lane:
                front = vehicle.getLanePosition(ident)
                traffic.append((front, front - vehicle.getLength(ident), ident))
        occupying = set()
        for due, task, rear, front in windows:
            occupants = sorted(
                ident
                for nose, tail, ident in traffic
                if nose > rear + 1e-6 and tail < front - 1e-6 and ident != task
            )
            occupying.update(occupants)
            if due - now == self.preparation_seconds:
                self.audit[task]["release_occupants"] = occupants
            if due == now:
                self.audit[task]["spawn_occupants"] = occupants

        targets = {}
        for due, task, rear, _ in windows:
            if due == now:
                continue
            upstream = max(
                ((nose, ident) for nose, _, ident in traffic if nose <= rear + 1e-6), default=None
            )
            if upstream is None:
                continue
            nose, ident = upstream
            if ident in self.task_ids or ident in occupying:
                continue
            target = self._braking_target(ident, rear - nose, dt)
            if target is not None:
                targets[ident] = min(target, targets.get(ident, target))
                self.audit[task]["yielded_vehicles"].add(ident)
        for ident, target in targets.items():
            vehicle.setSpeed(ident, target)
            self.controlled.add(ident)

    def before_step(self):
        if self.due:
            now = self.conn.simulation.getTime()
            if min(self.due) <= now + self.preparation_seconds:
                lanes = defaultdict(list)
                for due in self.due:
                    if now <= due <= now + self.preparation_seconds:
                        for lane, task, rear, front in self._layout(due):
                            lanes[lane].append((due, task, rear, front))
                dt = self.conn.simulation.getDeltaT()
                for lane, windows in lanes.items():
                    self._prepare_lane(lane, windows, now, dt)
        return super().before_step()

    def after_step(self):
        if self.controlled:
            # A teleporting vehicle is still registered in SUMO and must also be released.
            present = set(self.conn.vehicle.getIDList()) | set(
                self.conn.simulation.getStartingTeleportIDList()
            )
            for ident in sorted(self.controlled & present):
                self.conn.vehicle.setSpeed(ident, -1)
            self.controlled.clear()
        return super().after_step()

    def summary(self):
        result = super().summary()
        rows = []
        for record in self.records:
            audit = self.audit[record["id"]]
            rows.append(
                dict(
                    record,
                    release_occupants=audit["release_occupants"],
                    spawn_occupants=audit["spawn_occupants"],
                    yielded_vehicles=sorted(audit["yielded_vehicles"]),
                )
            )
        result.update(
            protocol=self.protocol,
            preparation_seconds=self.preparation_seconds,
            records=rows,
            release_occupied_tasks=sum(bool(r["release_occupants"]) for r in rows),
            spawn_overlap_tasks=sum(bool(r["spawn_occupants"]) for r in rows),
            yielded_vehicles=len({ident for r in rows for ident in r["yielded_vehicles"]}),
        )
        return result
