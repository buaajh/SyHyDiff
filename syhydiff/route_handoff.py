"""Relay a route-matched forecast between consecutive RSUs on an absolute clock."""

import json
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import ceil, inf
from pathlib import Path
from unittest.mock import patch

from .route_coordination import RouteChannel, aligned, arrival, upcoming


@dataclass(frozen=True)
class Handoff:
    task: str
    stage: str
    version: int
    priority: str
    source: str
    source_movement: int
    receiver: str
    movement: int
    route: tuple
    travel: int
    sent: int
    origin: int
    eta: float
    service: tuple
    occupancy: tuple
    source_kind: str
    source_plan_time: int | None
    stalled: bool
    shared: bool

    def key(self):
        return (
            self.task,
            self.stage,
            self.version,
            self.source,
            self.source_movement,
            self.receiver,
            self.movement,
        )

    def address(self):
        return dict(
            task_id=self.task,
            stage=self.stage,
            version=self.version,
            priority=self.priority,
            source=self.source,
            source_movement=self.source_movement,
            receiver=self.receiver,
            route_movement=self.movement,
            source_plan_time=self.source_plan_time,
        )


def release_eta(now, origin, occupancy, minimum):
    forecasts = [origin + h for h, value in enumerate(occupancy) if value and origin + h >= now]
    return max(now + minimum, forecasts[0]) if forecasts else now + minimum


class HandoffChannel(RouteChannel):
    def __init__(self):
        super().__init__()
        self.inflight = {}
        self.receiver_seen = set()
        self.events = []
        self.latent_bank = None

    def drop(self, key, reason, now):
        self.inflight.pop(key)
        self.receiver_seen.discard(key)
        self.counts["cancel_" + reason] += 1
        self.events.append(dict(t=now, event=reason, task=key[0], source=key[3], receiver=key[5]))

    def observe(self, now, conn, missions, covered):
        super().observe(now, conn, missions, covered)
        for key, p in tuple(self.inflight.items()):
            m = missions[p.task]
            local = covered.get(p.task)
            if not m.priority or (m.stage, m.rev) != (p.stage, p.version):
                self.drop(key, "stage_or_version", now)
            elif local and local[:2] == (p.receiver, p.movement):
                self.receiver_seen.add(key)
            elif key in self.receiver_seen:
                self.drop(key, "left_receiver", now)
            elif local and local[:2] != (p.source, p.source_movement):
                self.drop(key, "different_turn", now)

    def post(self, now, conn, roads, sig, m, src, sl, distance, cfg):
        v = conn.vehicle
        nxt = upcoming(v.getNextTLS(m.id), (src, sl), inf)
        if not nxt:
            return None
        dst, dl, gap = nxt
        if dst not in sig.greens or not 0 <= dl < len(sig.greens[dst][0]):
            return None
        route = tuple(v.getRoute(m.id)[max(0, v.getRouteIndex(m.id)) :])
        if not self.target_lanes(conn, dst, dl, route):
            return None
        cap = max(0.1, min(cfg.max_speed, v.getAllowedSpeed(m.id)))
        travel = max(1, ceil(gap / (cfg.max_speed * cfg.dt)))
        minimum = arrival(distance, v.getSpeed(m.id), cap, cfg.max_acceleration)
        g, o, age, stamp, kind = self.profile(sig, m, src, sl, minimum, now, cfg, True)
        anchor = now - age
        eta = release_eta(now, anchor, o, minimum) + travel
        mark = self.stationary.get((m.id, m.stage, m.rev, src, sl))
        p = Handoff(
            m.id,
            m.stage,
            m.rev,
            m.grade,
            src,
            sl,
            dst,
            dl,
            route,
            travel,
            now,
            anchor,
            eta,
            tuple(g),
            tuple(o),
            kind,
            stamp,
            bool(mark and now - mark[0] >= cfg.signal_stride),
            roads.radio[src] == roads.radio[dst],
        )
        old = self.inflight.get(p.key())
        # Keep the last accepted source token even if its short physical windows have expired.
        return replace(p, source_plan_time=old.source_plan_time if old is not None else None)

    def deliver(self, now, p, conn, sig, covered, cfg, contexts):
        left = p.eta - now
        if left >= cfg.horizon:
            self.counts["deferred_outside_horizon"] += 1
            return
        # Within B coverage, the task has sent B its current physical state too.
        # Between radios the only observation is the previously published message.
        local = covered.get(p.task)
        if local and local[:2] == (p.receiver, p.movement):
            cap = max(0.1, min(cfg.max_speed, conn.vehicle.getAllowedSpeed(p.task)))
            left = arrival(local[2], conn.vehicle.getSpeed(p.task), cap, cfg.max_acceleration)
        if left >= cfg.horizon:
            return
        age = now - p.origin
        g = aligned(p.service, age, p.travel, "from_upstream", cfg.horizon)
        o = aligned(p.occupancy, age, p.travel, "from_upstream", cfg.horizon)
        # When a fresh local measurement supersedes the old crossing time, use
        # the locally measured ETA. Drop stale mass before the future window.
        has_local = local and local[:2] == (p.receiver, p.movement)
        if has_local or not any(o):
            h = max(0, min(cfg.horizon - 1, round(left)))
            o = tuple(float(i == h) for i in range(cfg.horizon))
        turns = {p.movement: []}
        for turn, head in self.receiving_queue(conn, sig, p.receiver, p.movement, p.route):
            if turn == p.movement or left <= min(6, cfg.horizon):
                turns.setdefault(turn, []).append(head)
            else:
                self.counts["deferred_other_turn_head"] += 1
        here = "receiver" if has_local else ("source" if local else "between")
        for turn, heads in turns.items():
            msg = dict(
                p.address(),
                direction="from_upstream",
                movement=turn,
                source_kind=p.source_kind,
                source_sent_s=p.sent,
                absolute_eta_s=p.eta,
                age_s=now - p.sent,
                eta_s=max(0.0, left),
                travel_s=p.travel,
                queue_head=bool(heads),
                queue_head_ids=tuple(heads),
                stalled=p.stalled,
                shared_rsu=p.shared,
                task_location=here,
                service=g,
                occupancy=o,
            )
            self.record(now, msg, contexts)

    def record(self, now, msg, contexts):
        contexts[msg["receiver"]].append(msg)
        self.rows.append(dict(t=now, **msg))
        for name in (
            msg["direction"],
            msg["source_kind"],
            "intra_rsu" if msg["shared_rsu"] else "cross_rsu",
        ):
            self.counts[name] += 1
        self.counts["active_" + msg["task_location"]] += 1

    def reverse(self, now, p, sig, m, cfg, contexts):
        if p.travel >= cfg.horizon:
            return
        g, o, age, stamp, kind = self.profile(sig, m, p.receiver, p.movement, 0.0, now, cfg, False)
        g = aligned(g, age, p.travel, "from_downstream", cfg.horizon)
        if not any(g):
            return
        msg = dict(
            direction="from_downstream",
            source=p.receiver,
            source_movement=p.movement,
            receiver=p.source,
            movement=p.source_movement,
            task_id=p.task,
            stage=p.stage,
            priority=p.priority,
            version=p.version,
            route_movement=p.source_movement,
            source_plan_time=stamp,
            source_kind=kind,
            source_sent_s=now,
            absolute_eta_s=p.eta - p.travel,
            age_s=age,
            eta_s=max(0.0, p.eta - now - p.travel),
            travel_s=p.travel,
            stalled=p.stalled,
            queue_head=False,
            queue_head_ids=(),
            shared_rsu=p.shared,
            task_location="source",
            service=g,
            occupancy=(0.0,) * cfg.horizon,
        )
        self.record(now, msg, contexts)

    def refresh(self, now, conn, roads, sig, missions, covered, cfg):
        contexts = defaultdict(list)
        for ident, (src, sl, dist) in sorted(covered.items()):
            m = missions[ident]
            if not m.priority:
                continue
            p = self.post(now, conn, roads, sig, m, src, sl, dist, cfg)
            for key, old in tuple(self.inflight.items()):
                if old.task == ident and old.source == src and (p is None or key != p.key()):
                    self.drop(key, "updated_route", now)
            if p is None:
                continue
            self.counts["forecasts_published"] += 1
            if p.key() not in self.inflight:
                self.events.append(dict(t=now, event="first_publication", eta_s=p.eta - now, **p.address()))
            self.inflight[p.key()] = p
            self.reverse(now, p, sig, m, cfg, contexts)
        for key, p in tuple(self.inflight.items()):
            mission = missions[p.task]
            if not mission.priority or (mission.rev, mission.stage) != (p.version, p.stage):
                self.drop(key, "stage_or_version", now)
            elif now > p.eta + cfg.horizon:
                self.drop(key, "expired", now)
            else:
                self.deliver(now, p, conn, sig, covered, cfg, contexts)
        self.contexts = dict(contexts)
        self.active = {tls: now for tls in contexts}
        return self.contexts

    def accepted(self, now, sig, missions, covered, delivery, phase, cfg):
        super().accepted(now, sig, missions, covered, delivery, phase, cfg)
        self.latent_bank.executed(now, delivery.tls, delivery.choice.phase, phase)
        if phase != delivery.choice.phase:
            return
        plan = self.plans[delivery.tls]
        for key, p in tuple(self.inflight.items()):
            local = covered.get(p.task)
            if p.source != delivery.tls or not local or local[:2] != (p.source, p.source_movement):
                continue
            if delivery.versions.get(p.task) != p.version:
                continue
            source_g = tuple(row[p.source_movement] for row in plan.permission)
            source_o = plan.occupancy.get(
                (p.task, p.stage, p.version, p.source_movement), (0.0,) * len(source_g)
            )
            release_bin = next((i for i, v in enumerate(source_o) if v), None)
            # The native trajectory is speed-bounded; a forecast already in the
            # past or outside the horizon cannot certify that the car crossed.
            eta = p.eta if release_bin is None else max(now, plan.timestamp + release_bin) + p.travel
            kind = "projected_signal" if release_bin is None else "projected_plan_and_trajectory"
            update = replace(
                p,
                source_plan_time=plan.timestamp,
                origin=plan.timestamp,
                service=source_g,
                occupancy=source_o,
                eta=eta,
                source_kind=kind,
                sent=now,
            )
            captured = self.latent_bank.publish(
                dict(update.address(), published_at=now, source_release_bin=release_bin)
            )
            self.inflight[key] = (
                update if captured else replace(update, source_plan_time=p.source_plan_time)
            )
            self.counts["accepted_source_publications"] += 1


@contextmanager
def install_route_handoff(dest):
    """Associate service messages with the next controlled movement on the current route."""
    from . import service_opportunity as opportunity
    from .route_handoff_latent import install_handoff_latent

    channel = HandoffChannel()
    observe = opportunity.ServiceOpportunities.observe

    def sample(guard, conn, signals, missions, covered, now):
        result = observe(guard, conn, signals, missions, covered, now)
        channel.observe(now, conn, missions, covered)
        return result

    with (
        patch.object(opportunity.ServiceOpportunities, "observe", sample),
        install_handoff_latent(channel.context_for, Path(dest)) as bank,
    ):
        channel.latent_bank = bank
        yield channel
    audit = dict(
        counts=dict(channel.counts),
        message_count=len(channel.rows),
        messages=channel.rows,
        accepted_decisions=channel.executions,
        events=channel.events,
    )
    target = Path(dest) / "route_coordination.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(audit, allow_nan=False), encoding="utf-8")
    temp.replace(target)
