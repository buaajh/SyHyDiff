"""Align peer service windows and score feasible phases along the task route."""

from contextlib import contextmanager
from math import isfinite
from unittest.mock import patch

from . import adaptive_policy as adaptive

WINDOW_VALUE_S = 10.0


def route_profiles(messages, junction, horizon):
    """Translate peer windows into a local service profile on the native movement."""
    profiles = []
    for msg in messages:
        m = msg["movement"]
        if not 0 <= m < len(junction.queues) or msg.get("receiver", junction.id) != junction.id:
            raise ValueError("Route message addressed to the wrong movement or receiver")
        g, o = msg["service"], msg["occupancy"]
        if len(g) != horizon or len(o) != horizon:
            raise ValueError("Expected aligned peer windows on this decision horizon")
        if any(not isfinite(v) or not 0 <= v <= 1 for series in (g, o) for v in series):
            raise ValueError("Invalid route window")
        if msg["direction"] == "from_downstream":
            # Incoming G has already been shifted back by the connector travel time.
            profile = [green * (0.5 + 0.5 * arrival) for green, arrival in zip(g, o)]
        elif msg["direction"] == "from_upstream":
            # Start discharging the waiting movement before the arriving task.
            lead = min(6, round(1.8 * junction.queues[m]))
            demand = list(o)
            if not any(demand):
                eta = round(msg["eta_s"])
                if 0 <= eta < horizon:
                    demand[eta] = 1.0
            profile = [
                max(
                    (
                        demand[q] * (1.0 - 0.35 * (q - h) / max(1, lead))
                        for q in range(h, min(horizon, h + lead + 1))
                    ),
                    default=0.0,
                )
                for h in range(horizon)
            ]
        else:
            raise ValueError("Unrecognized route message direction")
        if not any(profile):
            continue
        priority = 1.35 if msg["priority"] == "H" else 1.0
        if msg["stalled"]:
            priority *= 1.6
        profiles.append((msg, profile, priority))
    return profiles


def service_utility(plan, profiles):
    """Expected fraction of each preferred service window covered by a feasible plan."""
    return sum(
        priority
        * sum(weight * state[msg["movement"]] for weight, state in zip(profile, plan.green))
        / max(1.0, sum(profile))
        for msg, profile, priority in profiles
    )


@contextmanager
def score_windows(profiles, latest):
    """Account for route windows without changing the number of diffusion candidates."""
    if not profiles:
        yield
        return

    base_score, base_service = adaptive.road_score, adaptive.service_plan

    def utility(plan):
        return WINDOW_VALUE_S * service_utility(plan, profiles)

    def score(junction, vehicles, plan, arrivals, deadlines):
        return base_score(junction, vehicles, plan, arrivals, deadlines) - utility(plan)

    def service(junction, vehicles, arrivals, config):
        original = base_service(junction, vehicles, arrivals, config)
        proposals = [original]
        moves = {msg["movement"] for msg, _, _ in profiles}
        for phase, lamps in enumerate(junction.greens):
            if phase != original.phases[0] and any(lamps[m] in "gG" for m in moves):
                proposals.append(adaptive.projected(junction, (phase, *original.phases[1:]), config))
        return min(proposals, key=lambda plan: score(junction, vehicles, plan, arrivals, latest))

    with patch.object(adaptive, "road_score", score), patch.object(adaptive, "service_plan", service):
        yield
