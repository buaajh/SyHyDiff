"""Causal lane observations shared by regular and mission-conditioned control."""

from collections import defaultdict

TRAFFIC_FIELDS = (
    "stopped",
    "approaching",
    "outbound_load",
    "outbound_queue",
    "free_spaces",
    "turn_share",
    "protected",
    "observed",
)


class TrafficFeatures:
    def __init__(self, conn, signals, *, subscribe=True):
        from traci import constants as tc

        self.count = tc.LAST_STEP_VEHICLE_NUMBER
        self.halt = tc.LAST_STEP_VEHICLE_HALTING_NUMBER
        self.links = {}
        self.destinations = defaultdict(set)
        lanes = set()
        for tls, greens in signals.greens.items():
            turns = []
            for i, links in enumerate(conn.trafficlight.getControlledLinks(tls)):
                protected = float(any(phase[i] == "G" for phase in greens))
                group = []
                for origin, dest, _ in links:
                    lanes.update((origin, dest))
                    self.destinations[origin].add(dest)
                    group.append((origin, dest, protected))
                turns.append(group)
            self.links[tls] = turns
        self.capacity = {}
        self.nearby = {}
        for lane in sorted(lanes):
            length = max(1.0, conn.lane.getLength(lane))
            self.capacity[lane] = max(1.0, length / 7.5)
            self.nearby[lane] = min(1.0, 15.0 * conn.lane.getMaxSpeed(lane) / length)
            if subscribe:
                conn.lane.subscribe(lane, (self.count, self.halt))

    def read(self, tls, states):
        rows = []
        for group in self.links[tls]:
            values = []
            for src, dst, protected in group:
                if src not in states or dst not in states:
                    continue
                incoming, outgoing = states[src], states[dst]
                stopped = incoming[self.halt]
                moving = max(0, incoming[self.count] - stopped)
                n, cap = outgoing[self.count], self.capacity[dst]
                values.append(
                    (
                        min(2.0, stopped / 5.0),
                        min(2.0, moving * self.nearby[src] / 5.0),
                        min(2.0, n / cap),
                        min(2.0, outgoing[self.halt] / cap),
                        min(1.0, max(0.0, cap - n) / 10.0),
                        1.0 / len(self.destinations[src]),
                        protected,
                        1.0,
                    )
                )
            if values:
                rows.append([sum(column) / len(values) for column in zip(*values)])
            else:
                rows.append([0.0] * len(TRAFFIC_FIELDS))
        return rows
