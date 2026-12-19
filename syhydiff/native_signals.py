"""Local signal service for native SUMO traffic, preserving its movement/foe geometry."""

import xml.etree.ElementTree as ET
from collections import defaultdict

from .sumo_run import Signals


def _paths(net):
    """Associate the entire via chain of each movement with its local request index."""
    root = ET.parse(net).getroot()
    junctions = {j.get("id"): j for j in root.findall("junction")}
    end = {e.get("id"): e.get("to") for e in root.findall("edge")}
    continuations = defaultdict(set)
    connections = root.findall("connection")
    for conn in connections:
        if conn.get("from").startswith(":"):
            upstream = f"{conn.get('from')}_{conn.get('fromLane')}"
            out = f"{conn.get('to')}_{conn.get('toLane')}"
            continuations[upstream, out].add(conn.get("via") or "")
    movements = {}
    tls_links = defaultdict(lambda: defaultdict(set))
    owners = defaultdict(set)
    for row in connections:
        origin = row.get("from")
        if origin.startswith(":") or not row.get("via"):
            continue
        destination = f"{row.get('to')}_{row.get('toLane')}"
        key = (f"{origin}_{row.get('fromLane')}", destination, row.get("via"))
        jid = end.get(origin)
        j = junctions.get(jid)
        chain = []
        lane = row.get("via")
        while lane and lane not in chain:
            chain.append(lane)
            successors = continuations.get((lane, destination), set())
            if len(successors) != 1:
                break
            lane = next(iter(successors))
        indices = j.get("intLanes", "").split() if j is not None else []
        matches = {indices.index(l) for l in chain if l in indices}
        local = next(iter(matches)) if len(matches) == 1 and lane == "" else None
        requests = (
            {int(r.get("index")): r.get("foes", "")[::-1] for r in j.findall("request")}
            if j is not None
            else {}
        )
        foes = requests.get(local)
        if foes and len(foes) != len(requests):
            foes = None
        movements[key] = (jid, local, foes, destination)
        for l in chain:
            owners[l].add(key)
        if row.get("tl") is not None:
            tls_links[row.get("tl")][int(row.get("linkIndex"))].add(key)
    return movements, tls_links, owners


def _possible_conflict(first, second, movements):
    if first == second:
        return False
    ja, ia, fa, to_a = movements[first]
    jb, ib, fb, to_b = movements[second]
    if to_a == to_b:
        return True  # Distinct incoming trajectories merge into the same exit lane.
    if None in (ja, jb, ia, ib, fa, fb):
        return True
    if ja != jb:
        return False
    if ia >= len(fb) or ib >= len(fa):
        return True
    return fa[ib] == "1" or fb[ia] == "1"


class ConflictAwareSignals(Signals):
    """Index conflicting internal lanes for the emergency service guard."""

    def __init__(self, conn, roads, net_path, min_green=5, max_green=60, yellow=3, all_red=1):
        super().__init__(conn, roads, min_green, max_green, yellow, all_red)
        movements, tls_links, owners = _paths(net_path)
        self.blockers = {}
        for tls, greens in self.greens.items():
            for index, green in enumerate(greens):
                active = [i for i, lamp in enumerate(green) if lamp in "gG"]
                targets = set().union(*(tls_links[tls][i] for i in active))
                if not targets or any(not tls_links[tls][i] for i in active):
                    blocked = roads.internal[tls]
                else:
                    blocked = {
                        lane
                        for lane in roads.internal[tls]
                        if not owners[lane]
                        or any(
                            _possible_conflict(source, target, movements)
                            for source in owners[lane]
                            for target in targets
                        )
                    }
                self.blockers[tls, index] = tuple(sorted(blocked))
