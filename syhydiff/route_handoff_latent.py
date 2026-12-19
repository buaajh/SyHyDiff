"""Causal handoff of a task's movement/time latent across one routed hop."""

import json
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from unittest.mock import patch

import torch

from . import adaptive_policy as adaptive
from .route_latent import route_profiles, score_windows

# Limit peer influence relative to the magnitude of each local token.
LATENT_STRENGTH = 0.70


def identity(msg):
    """Match the real routed destination movement, including for a receiver-side queue head."""
    return (
        msg["task_id"],
        msg["stage"],
        msg["version"],
        msg["source"],
        msg["source_movement"],
        msg["receiver"],
        msg["route_movement"],
        msg["source_plan_time"],
    )


@dataclass
class Packet:
    sent: int
    release_bin: int
    series: torch.Tensor


class HandoffBank:
    def __init__(self, ttl=120, capacity=512):
        self.ttl = ttl
        self.capacity = capacity
        self.pending = {}
        self.packets = OrderedDict()
        self.executions = {}
        self.decisions = set()
        self.publications = self.evictions = 0

    def remember(self, tls, stamp, model, batch, report, mask, phase_plan):
        # A temporary source record becomes transmissible only after the native
        # executor accepts the very same plan and explicitly publishes a task key.
        self.pending[tls] = dict(
            stamp=stamp,
            model=model,
            batch=batch,
            report=report,
            mask=mask,
            green=phase_plan.green,
            encoded=None,
        )

    @torch.no_grad()
    def publish(self, msg):
        key = identity(msg)
        stamp = msg["source_plan_time"]
        sent = msg.get("published_at", stamp)
        source = self.pending.get(msg["source"])
        if source is None or stamp is None or source["stamp"] != stamp or sent < stamp:
            return False
        move = msg["source_movement"]
        green = source["green"]
        if not 0 <= move < len(green[0]):
            return False
        release = msg.get("source_release_bin")
        if release is None:
            release = next((h for h, row in enumerate(green) if row[move]), None)
        if release is None or not 0 <= release < len(green):
            return False
        if key in self.packets:
            return True
        if source["encoded"] is None:
            batch, mask = source["batch"], source["mask"]
            perm = batch["movement_features"].new_tensor([green])
            # Re-encode the accepted service plan in the sender's learned signal
            # basis. A single centering vector preserves temporal differences.
            tokens = source["model"]._road_tokens(batch, perm, source["report"], mask)[0].detach()
            source["encoded"] = tokens - tokens[:, mask[0]].mean(dim=(0, 1))
        vector = source["encoded"][:, move].clone()
        self.packets[key] = Packet(sent, int(release), vector)
        self.publications += 1
        expired = [k for k, p in self.packets.items() if sent - p.sent > self.ttl]
        for old in expired:
            del self.packets[old]
        while len(self.packets) > self.capacity:
            self.packets.popitem(last=False)
            self.evictions += 1
        return True

    def lookup(self, msg, now):
        packet = self.packets.get(identity(msg))
        if packet is None or not packet.sent < now or not 0 < now - msg["source_plan_time"] <= self.ttl:
            return None
        return packet

    def executed(self, now, tls, requested, target):
        key = (now, tls)
        if key in self.decisions:
            self.executions[key] = (int(requested), int(target))


def fuse(local, profiles, bank, now):
    """Align sender release to current receiver ETA. Out-of-domain bins carry zero residual."""
    residual = torch.zeros_like(local)
    hits = []
    horizon = local.shape[1]
    for msg, profile, priority in profiles:
        packet = bank.lookup(msg, now)
        if packet is None:
            continue
        eta = msg["eta_s"]
        if not isfinite(eta):
            raise ValueError("Non-finite receiver ETA")
        # Both clocks use one-second bins. Receiving bin ETA corresponds to
        # release_bin at A even when many seconds were spent on the connector.
        source_bin = torch.arange(horizon, device=local.device) + packet.release_bin - round(eta)
        window = local.new_tensor(profile)
        keep = (source_bin >= 0) & (source_bin < len(packet.series)) & (window > 0)
        if not bool(keep.any()):
            continue
        move = msg["movement"]
        residual[0, keep, move] += (
            min(2.0, priority) * window[keep, None] * packet.series.to(local)[source_bin[keep]]
        )
        bins = source_bin[keep]
        hits.append(
            dict(
                task=msg["task_id"],
                source=msg["source"],
                target_movement=move,
                route_movement=msg["route_movement"],
                source_plan_time=msg["source_plan_time"],
                sent=packet.sent,
                age_s=now - msg["source_plan_time"],
                source_release_bin=packet.release_bin,
                source_bins=bins.tolist(),
                receiver_bins=keep.nonzero().flatten().tolist(),
            )
        )
    if not hits:
        return local, 0.0, hits
    norm = residual.norm(dim=-1, keepdim=True)
    residual *= LATENT_STRENGTH * (local.norm(dim=-1, keepdim=True) / norm.clamp_min(1e-8)).clamp_max(1.0)
    return local + residual, float(residual.detach().norm()), hits


@contextmanager
def install_handoff_latent(context_for, dest):
    """Use the last accepted upstream plan when generating a downstream phase sequence."""
    bank = HandoffBank()
    choose_original = adaptive.choose_signal
    details = []
    rounds = 0

    def choose(ctrl, junction, vehicles, batch, masks, context, report, arrivals, latest, previous):
        nonlocal rounds
        rounds += 1
        model = ctrl.model
        now = junction.now
        profiles = route_profiles(context_for(junction.id), junction, model.config.horizon)
        raw = model._road_tokens
        magnitude = 0.0
        matches = []

        def tokens(*args):
            nonlocal magnitude, matches
            local = raw(*args)
            if not profiles:
                return local
            output, magnitude, matches = fuse(local, profiles, bank, now)
            return output

        with patch.object(model, "_road_tokens", tokens), score_windows(profiles, latest):
            plan = choose_original(
                ctrl, junction, vehicles, batch, masks, context, report, arrivals, latest, previous
            )
        bank.remember(junction.id, now, model, batch, report, masks[1], plan)
        if profiles:
            details.append(
                dict(
                    t=now,
                    tls=junction.id,
                    messages=len(profiles),
                    hidden_delta_l2=magnitude,
                    chosen=plan.phases[0],
                    source_tokens_used=len(matches),
                    matches=matches,
                )
            )
            bank.decisions.add((now, junction.id))
        return plan

    with patch.object(adaptive, "choose_signal", choose):
        yield bank

    for row in details:
        key = row["t"], row["tls"]
        if key in bank.executions:
            row["requested_phase"], row["executed_target"] = bank.executions[key]
    counts = dict(
        total_rounds=rounds,
        rounds_with_messages=len(details),
        published_source_packets=bank.publications,
        capacity_evictions=bank.evictions,
        source_tokens_used=sum(r["source_tokens_used"] for r in details),
        positive_hidden_rounds=sum(r["hidden_delta_l2"] > 0 for r in details),
    )
    data = dict(schema=1, counts=counts, rows=details, token_ttl_s=bank.ttl)
    path = dest / "route_latent_audit.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
    tmp.replace(path)
