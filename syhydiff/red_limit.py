"""Observe real per-link red intervals and reserve a feasible sequence of greens."""

from functools import lru_cache


def _ceiling_multiple(value, step):
    return ((value + step - 1) // step) * step


class _Menu:
    def __init__(self, greens):
        if not greens or not greens[0] or any(len(p) != len(greens[0]) for p in greens):
            raise ValueError("Invalid signal menu")
        self.width = len(greens[0])
        groups = {}
        for link in range(self.width):
            servers = tuple(i for i, state in enumerate(greens) if state[link] in "Gg")
            if servers:
                groups.setdefault(servers, []).append(link)
        if not groups:
            raise ValueError("Signal menu has no serviceable movement")
        self.groups = tuple(tuple(links) for links in groups.values())
        self.links = sorted(link for links in self.groups for link in links)
        self.masks = tuple(
            sum(1 << j for j, servers in enumerate(groups) if p in servers) for p in range(len(greens))
        )
        self.all_groups = (1 << len(groups)) - 1
        self.cover_length = {}
        for served in self.masks:
            self._remaining(served)

    def _remaining(self, served):
        """Minimum number of additional phase changes needed to revisit all movements."""
        if served not in self.cover_length:
            if served == self.all_groups:
                self.cover_length[served] = 0
            else:
                self.cover_length[served] = 1 + min(
                    self._remaining(served | action) for action in self.masks if action & ~served
                )
        return self.cover_length[served]


class RedLimitGuard:
    """Observe interval [now, now+1) after final lamp commands and before simulationStep.

    Call choose only when the light is green and can accept a command. A proposed
    action survives if a subsequent cover of all serviceable movements still
    meets their observed red deadlines under the reserved clearance times.
    """

    def __init__(
        self,
        greens,
        max_red=120,
        min_green=5,
        yellow=3,
        all_red=1,
        decision_stride=5,
        max_green=60,
        clearance_margin=5,
    ):
        if not (
            max_red > 0
            and decision_stride > 0
            and 0 < min_green <= max_green
            and min(yellow, all_red, clearance_margin) >= 0
        ):
            raise ValueError("Invalid red guard timing")
        self.limit = max_red
        self.min_green = min_green
        self.max_green = max_green
        self.stride = decision_stride
        self.clearance = yellow + all_red + clearance_margin
        self.spacing = _ceiling_multiple(self.clearance + min_green, self.stride)
        self.menus = {}
        self.stats = {}
        cache = {}
        for tls, states in greens.items():
            key = tuple(states)
            if key not in cache:
                cache[key] = _Menu(key)
            menu = self.menus[tls] = cache[key]
            self.stats[tls] = dict(
                age=[0] * menu.width,
                peak=[0] * menu.width,
                events=[0] * menu.width,
                excess=[0] * menu.width,
                interventions=0,
                infeasible=0,
            )
        self.observed_seconds = 0
        self.last_observed = None

    def observe(self, now, actual_lamps_by_tls):
        if self.last_observed is not None and now != self.last_observed + 1:
            raise ValueError("Red observations require consecutive one-second intervals")
        if self.menus.keys() != actual_lamps_by_tls.keys():
            raise ValueError("Observed signals differ from the bound menu")
        for tls, state in actual_lamps_by_tls.items():
            menu = self.menus[tls]
            if len(state) != menu.width:
                raise ValueError(f"Unexpected lamp state at {tls}")
            row = self.stats[tls]
            for link in menu.links:
                if state[link] in "Gg":
                    row["age"][link] = 0
                    continue
                age = row["age"][link] + 1
                row["age"][link] = age
                row["peak"][link] = max(row["peak"][link], age)
                if age > self.limit:
                    row["excess"][link] += 1
                    row["events"][link] += int(age == self.limit + 1)
        self.observed_seconds += 1
        self.last_observed = now

    def choose(self, tls, current, proposal, green_age, now):
        menu = self.menus[tls]
        if current not in range(len(menu.masks)) or proposal not in range(len(menu.masks)):
            raise ValueError(f"Invalid phase at {tls}")
        if green_age < self.min_green or len(menu.masks) == 1:
            return current
        row = self.stats[tls]
        ages = tuple(max(row["age"][link] for link in group) for group in menu.groups)
        order = sorted(range(len(ages)), key=lambda i: -ages[i])
        allowed = [i for i in range(len(menu.masks)) if i != current or green_age < self.max_green]

        def pending_age(served):
            return next((ages[i] for i in order if not (served & (1 << i))), 0)

        def feasible(candidate):
            mask = menu.masks[candidate]
            first_delay = 0 if candidate == current else self.clearance
            # An overdue movement can still be served immediately. Its recorded
            # past violation is never removed. Additional red seconds count.
            if first_delay and ages[order[0]] + first_delay > self.limit:
                return False
            if mask == menu.all_groups:
                return True
            if candidate == current:
                second = self.stride + self.clearance
            else:
                second = (
                    _ceiling_multiple(now + self.clearance + self.min_green, self.stride)
                    - now
                    + self.clearance
                )

            @lru_cache(maxsize=None)
            def cover(served, extra):
                needed = menu.cover_length[served]
                # Repeating this covering sequence must also serve the first
                # phase in time on its next visit. Overlapping phase permissions
                # can make this conservative.
                if (1 + extra + needed) * self.spacing - self.min_green > self.limit:
                    return False
                if needed == 0:
                    return True
                when = second + extra * self.spacing
                oldest = pending_age(served)
                if oldest + when > self.limit:
                    return False
                if oldest + when + (needed - 1) * self.spacing <= self.limit:
                    return True
                return any(cover(served | mask, extra + 1) for mask in menu.masks if mask & ~served)

            return cover(mask, 0)

        if proposal in allowed and feasible(proposal):
            return proposal

        def priority(candidate):
            # Rank alternatives by service to the oldest observed red first.
            # When identical movement groups have the same ages, prefer more
            # simultaneous service; stable phase order resolves remaining ties.
            mask = menu.masks[candidate]
            served_ages = sorted((ages[i] for i in order if mask & (1 << i)), reverse=True)
            return (tuple(served_ages), candidate == proposal, candidate == current, -candidate)

        ranked = sorted(allowed, key=priority, reverse=True)
        winner = next((p for p in ranked if feasible(p)), None)
        if winner is None:
            row["infeasible"] += 1
            winner = ranked[0]
        row["interventions"] += int(winner != proposal)
        return winner

    def summary(self):
        by_tls = {}
        for tls, menu in self.menus.items():
            row = self.stats[tls]
            movements = {
                str(i): dict(
                    max_red_s=row["peak"][i],
                    over_limit_events=row["events"][i],
                    over_limit_seconds=row["excess"][i],
                )
                for i in menu.links
            }
            by_tls[tls] = dict(
                max_red_s=max(row["peak"]),
                over_limit_events=sum(row["events"]),
                over_limit_movement_seconds=sum(row["excess"]),
                interventions=row["interventions"],
                no_feasible_cover_decisions=row["infeasible"],
                movements=movements,
            )
        return dict(
            limit_s=self.limit,
            observed_seconds=self.observed_seconds,
            movement_count=sum(len(m.links) for m in self.menus.values()),
            max_red_s=max((r["max_red_s"] for r in by_tls.values()), default=0),
            over_limit_events=sum(r["over_limit_events"] for r in by_tls.values()),
            over_limit_movement_seconds=sum(r["over_limit_movement_seconds"] for r in by_tls.values()),
            interventions=sum(r["interventions"] for r in by_tls.values()),
            no_feasible_cover_decisions=sum(r["no_feasible_cover_decisions"] for r in by_tls.values()),
            assumed_clearance_s=self.clearance,
            decision_stride_s=self.stride,
            by_tls=by_tls,
        )
