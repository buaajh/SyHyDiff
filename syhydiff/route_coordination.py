"""Route-matched, one-hop intentions for the existing signal and vehicle planners."""

from collections import Counter
from dataclasses import dataclass
from math import sqrt


@dataclass(frozen=True)
class Published:
    timestamp: int
    permission: tuple
    occupancy: dict


def aligned(values, age, travel, direction, horizon):
    """Read a sender forecast at receiver-time bins, shifted by intersignal travel."""
    shift = -travel if direction == "from_upstream" else travel
    return tuple(
        float(values[j]) if 0 <= j < len(values) else 0.0 for j in (h + age + shift for h in range(horizon))
    )


def arrival(distance, speed, cap, acceleration):
    """Earliest stop-line arrival under the cap, in seconds."""
    speed = min(cap, max(0.0, speed))
    reach = (cap * cap - speed * speed) / (2 * acceleration)
    if distance <= reach:
        return (sqrt(speed * speed + 2 * acceleration * max(0.0, distance)) - speed) / acceleration
    return (cap - speed) / acceleration + (distance - reach) / cap


def entry_profile(actions, distance, speed, limit, cfg):
    """Encode native bounded actions as mass on the first stop-line crossing bin."""
    values = [0.0] * cfg.horizon
    for h, action in enumerate(actions[: cfg.horizon]):
        speed = min(
            limit, max(0.0, speed + max(cfg.min_acceleration, min(cfg.max_acceleration, action)) * cfg.dt)
        )
        distance -= speed * cfg.dt
        if distance <= 0:
            values[h] = 1.0
            break
    return tuple(values)


def upcoming(links, current, maximum):
    """Only take the next physical junction on the installed route, before the horizon."""
    if not links or links[0][:2] != current or links[0][2] < 0:
        return None
    for target, movement, distance, _ in links[1:]:
        if target == current[0]:
            continue
        gap = distance - links[0][2]
        if movement < 0 or gap <= 0 or gap > maximum:
            return None
        return target, movement, gap
    return None


class RouteChannel:
    def __init__(self):
        self.plans = {}
        self.stationary = {}
        self.contexts = {}
        self.rows = []
        self.executions = []
        self.counts = Counter()
        self.route_turns = {}
        self.active = {}

    def context_for(self, tls):
        return self.contexts.get(tls, ())

    def observe(self, now, conn, missions, covered):
        current = {}
        for ident, (tls, link, dist) in covered.items():
            m = missions[ident]
            key = (ident, m.stage, m.rev, tls, link)
            if (
                m.priority
                and conn.vehicle.getSpeed(ident) < 0.5
                and conn.trafficlight.getRedYellowGreenState(tls)[link] in "Gg"
            ):
                old = self.stationary.get(key)
                start = old[0] if old and abs(old[1] - dist) < 1.0 else now
                anchor = old[1] if old and start == old[0] else dist
                current[key] = start, anchor
        self.stationary = current

    def local_profile(self, sig, tls, movement, now, cfg):
        """Known residual green or the planned target after an active clearance."""
        if tls in sig.clearing:
            since, phase = sig.clearing[tls]
            begin = max(0, since + sig.yellow + sig.all_red - now)
            end = begin + sig.min_green
            on = sig.greens[tls][phase][movement] in "Gg"
        elif tls in sig.active:
            on = sig.greens[tls][sig.active[tls]][movement] in "Gg"
            begin, end = 0, max(1, sig.min_green - (now - sig.start[tls]))
        else:
            on = sig.conn.trafficlight.getRedYellowGreenState(tls)[movement] in "Gg"
            begin, end = 0, 1
        return tuple(float(on and begin <= h < end) for h in range(cfg.horizon))

    def profile(self, sig, m, tls, movement, eta, now, cfg, sender_has_vehicle):
        plan = self.plans.get(tls)
        key = (m.id, m.stage, m.rev, movement)
        if plan is not None and 0 < now - plan.timestamp <= cfg.signal_stride:
            age = int(now - plan.timestamp)
            green = tuple(row[movement] for row in plan.permission)
            lamp = sig.conn.trafficlight.getRedYellowGreenState(tls)[movement] in "gG"
            if age < len(green) and bool(green[age]) == lamp:
                if key in plan.occupancy:
                    return green, plan.occupancy[key], age, plan.timestamp, "projected_plan_and_trajectory"
                if not sender_has_vehicle:
                    return green, (0.0,) * len(green), age, plan.timestamp, "projected_signal"
        g = self.local_profile(sig, tls, movement, now, cfg)
        o = [0.0] * cfg.horizon
        if sender_has_vehicle and 0 <= eta < cfg.horizon:
            o[int(eta)] = 1.0
        return g, tuple(o), 0, None, "local_estimate"

    def target_lanes(self, conn, tls, link, route):
        """Match route edge pairs because one native link index may control multiple turns."""
        key = tls, link
        if key not in self.route_turns:
            connections = conn.trafficlight.getControlledLinks(tls)[link]
            self.route_turns[key] = tuple(
                (a.rsplit("_", 1)[0], b.rsplit("_", 1)[0], a) for a, b, _ in connections
            )
        turns = self.route_turns[key]
        for a, b in zip(route, route[1:]):
            lanes = sorted({lane for before, after, lane in turns if before == a and after == b})
            if lanes:
                return lanes
        return ()

    def receiving_queue(self, conn, sig, tls, link, route):
        # Each receiver observes its own approaching queues. Preserve other turning
        # intentions on a shared ingress when the queue head precedes the task.
        leaders = []
        for lane in self.target_lanes(conn, tls, link, route):
            ids = conn.lane.getLastStepVehicleIDs(lane)
            if not ids:
                continue
            head = max(ids, key=conn.vehicle.getLanePosition)
            if conn.vehicle.getSpeed(head) >= 0.5 or conn.vehicle.getWaitingTime(head) < 1:
                continue
            nxt = conn.vehicle.getNextTLS(head)
            if nxt and nxt[0][0] == tls and 0 <= nxt[0][1] < len(sig.greens[tls][0]):
                leaders.append((nxt[0][1], head))
        return leaders

    def accepted(self, now, sig, missions, covered, delivery, phase, cfg):
        tls = delivery.tls
        desired = delivery.choice
        if tls in self.active and self.active[tls] == now:
            self.executions.append(
                dict(
                    t=now,
                    tls=tls,
                    requested=desired.phase,
                    target=phase,
                    active=sig.active[tls],
                    in_clearance=tls in sig.clearing,
                    local_vehicles=len(delivery.versions),
                    messages=len(self.contexts[tls]),
                )
            )
        if phase != desired.phase:
            self.plans.pop(tls, None)
            return
        occupancy = {}
        v = sig.conn.vehicle
        for ident, actions in desired.accelerations.items():
            m = missions[ident]
            if ident in covered and m.rev == delivery.versions.get(ident):
                current, link, dist = covered[ident]
                if current == tls:
                    occupancy[(ident, m.stage, m.rev, link)] = entry_profile(
                        actions, dist, v.getSpeed(ident), min(cfg.max_speed, v.getAllowedSpeed(ident)), cfg
                    )
        self.plans[tls] = Published(delivery.started, desired.permission, occupancy)
