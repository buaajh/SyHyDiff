"""Per-message RSU/vehicle channel on SUMO's decisecond physical clock."""

import json
import random
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import isclose, isfinite
from pathlib import Path
from unittest.mock import patch

TICK_S = 0.1
DIRECTION = {
    "initial_upload": "uplink",
    "initial_window": "downlink",
    "report": "uplink",
    "window_update": "downlink",
}
KINDS = tuple(DIRECTION)


def tick(seconds):
    units = seconds / TICK_S
    nearest = round(units)
    if not isclose(units, nearest, rel_tol=0, abs_tol=1e-7):
        raise ValueError(f"Radio timestamp {seconds} s is off the simulation grid")
    return nearest


@dataclass
class _Transaction:
    record: dict
    last_kind: str = ""
    due_tick: int | None = None
    pending: list = field(default_factory=list)


class RadioPackets:
    """Track independent receiver-level erasures; co-scheduled receivers share one delay."""

    def __init__(self, seed, *, network="", delay_s=0.1, loss=0.01):
        if not isfinite(delay_s) or delay_s < 0 or not 0 <= loss <= 1:
            raise ValueError("Invalid radio delay or loss probability")
        self.delay_ticks = tick(delay_s)
        self.delay_s = delay_s
        self.loss = loss
        self.network = network
        self.seed = seed
        self.rng = random.Random(f"SyHyDiff/radio-v1/{network}/{seed}")
        self.transactions = []
        self.packets = []

    def begin(self, tls, ids, now):
        receivers = sorted(ids)
        if not receivers or len(set(receivers)) != len(receivers):
            raise ValueError("A wireless transaction requires unique participating vehicles")
        record = dict(
            id=len(self.transactions) + 1,
            tls=tls,
            vehicles=receivers,
            start_tick=tick(now),
            end_tick=None,
            status="active",
        )
        self.transactions.append(record)
        return _Transaction(record)

    def send(self, tx, kind, ids, now):
        """Emit a single leg, return the time when loss or delivery becomes observable."""
        receivers = sorted(ids)
        participants = tx.record["vehicles"]
        number = KINDS.index(kind)
        if tx.record["status"] != "active" or tx.pending:
            raise ValueError("Cannot send for a closed transaction or before receiving the preceding leg")
        if number != (KINDS.index(tx.last_kind) + 1 if tx.last_kind else 0):
            raise ValueError(f"Unexpected radio leg {kind!r} following {tx.last_kind!r}")
        when = tick(now)
        if when < tx.record["start_tick"] or (tx.due_tick is not None and when < tx.due_tick):
            raise ValueError("A message cannot precede its causal predecessor")
        if (
            not receivers
            or len(set(receivers)) != len(receivers)
            or not set(receivers) <= set(participants)
            or (number < 2 and receivers != participants)
        ):
            raise ValueError(f"Unexpected recipients for radio leg {kind}")
        due = when + self.delay_ticks
        for vehicle in receivers:
            erased = self.rng.random() < self.loss
            packet = dict(
                tx=tx.record["id"],
                kind=kind,
                vehicle=vehicle,
                direction=DIRECTION[kind],
                send_tick=when,
                due_tick=due,
                receive_tick=None,
                status="in_flight",
            )
            self.packets.append(packet)
            tx.pending.append((packet, erased))
        tx.last_kind = kind
        tx.due_tick = due
        return due / 10.0

    def receive(self, tx, now):
        """Resolve every receiver in the leg; discard the joint transaction if any failed."""
        when = tick(now)
        if not tx.pending or tx.record["status"] != "active" or when != tx.due_tick:
            raise ValueError("Radio delivery must occur on the scheduled physical tick")
        success = True
        for packet, erased in tx.pending:
            packet["status"] = "lost" if erased else "delivered"
            if erased:
                success = False
            else:
                packet["receive_tick"] = when
        tx.pending.clear()
        if not success:
            tx.record.update(status="dropped", end_tick=when, failed_kind=tx.last_kind)
        return success

    def finish(self, tx, now, *, status="applied"):
        when = tick(now)
        if (
            tx.record["status"] != "active"
            or tx.pending
            or when < tx.record["start_tick"]
            or (tx.due_tick is not None and when < tx.due_tick)
        ):
            raise ValueError("Closing a radio transaction outside its valid execution interval")
        if status in ("active", "dropped") or (status == "applied" and tx.last_kind not in KINDS[1:]):
            raise ValueError(f"Invalid radio termination {status!r} after {tx.last_kind!r}")
        tx.record.update(end_tick=when, status=status)

    @property
    def counts(self):
        counts = dict(
            transactions=len(self.transactions),
            sent=len(self.packets),
            lost=0,
            delivered=0,
            applied=0,
            dropped=0,
            invalidated=0,
        )
        for row in self.packets:
            status = row["status"]
            counts[status] = counts.get(status, 0) + 1
        for row in self.transactions:
            status = row["status"]
            counts[status] = counts.get(status, 0) + 1
        return counts

    def write(self, dest):
        counts = self.counts
        if (
            counts.get("active")
            or counts.get("in_flight")
            or counts["sent"] != counts["delivered"] + counts["lost"]
        ):
            raise ValueError("Simulation ended with unaccounted radio traffic")
        record = dict(
            schema=1,
            tick_s=TICK_S,
            delay_s=self.delay_s,
            loss_probability=self.loss,
            network=self.network,
            seed=self.seed,
            counts=counts,
            transactions=self.transactions,
            packets=self.packets,
        )
        path = Path(dest) / "radio_audit.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
        temp.replace(path)


@dataclass
class Intents:
    reports: tuple = ()
    updates: tuple = ()


@contextmanager
def capture_intents():
    """Read per-vehicle message addresses from the policy's own request and window checks."""
    from . import adaptive_policy

    intents = Intents()
    original_revisions = adaptive_policy.revisions
    original_signal = adaptive_policy.choose_signal

    def revisions(*args, **kwargs):
        requested = original_revisions(*args, **kwargs)
        intents.reports = tuple(sorted(requested))
        return requested

    def signal(controller, junction, vehicles, batch, masks, context, report, arrivals, latest, previous):
        plan = original_signal(
            controller, junction, vehicles, batch, masks, context, report, arrivals, latest, previous
        )
        if previous is not None:
            intents.updates = tuple(
                sorted(
                    v.id
                    for v in vehicles
                    if adaptive_policy.window(plan, v.movement)
                    != adaptive_policy.window(previous, v.movement)
                )
            )
        return plan

    with (
        patch.object(adaptive_policy, "revisions", revisions),
        patch.object(adaptive_policy, "choose_signal", signal),
    ):
        yield intents
