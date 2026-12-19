"""Fixed yellow and all-red signal transitions."""


def apply_timed_transition(self, now):
    """Finish a requested switch after its configured yellow and all-red intervals."""
    for tls, (start, target) in list(self.clearing.items()):
        elapsed = now - start
        target_state = self.greens[tls][target]
        if elapsed == self.yellow:
            self.conn.trafficlight.setRedYellowGreenState(tls, "r" * len(target_state))
        if elapsed >= self.yellow + self.all_red:
            self.conn.trafficlight.setRedYellowGreenState(tls, target_state)
            self.active[tls] = target
            self.start[tls] = now
            del self.clearing[tls]
