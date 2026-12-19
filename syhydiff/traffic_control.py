"""Traffic-responsive signal support and local arrival estimates for SyHyDiff."""

from math import sqrt


def local_arrival(distance, speed, max_speed=12.0, acceleration=1.9):
    """Earliest stop-line arrival on the reported approach, in seconds."""
    speed = min(max(speed, 0.0), max_speed)
    distance = max(0.0, distance)
    to_limit = (max_speed**2 - speed**2) / (2.0 * acceleration)
    if distance <= to_limit:
        return (sqrt(speed**2 + 2.0 * acceleration * distance) - speed) / acceleration
    return (max_speed - speed) / acceleration + (distance - to_limit) / max_speed
