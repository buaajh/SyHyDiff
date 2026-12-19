"""Use the deployed signal generator for every local non-emergency phase choice."""

import json
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from time import perf_counter
from unittest.mock import patch

import torch
from torch.nn.functional import pad

from .adaptive_policy import Plan, road_score
from .controller import JunctionInput, encode, project_plan


@lru_cache(maxsize=8192)
def empty_plan(timing, phases, horizon, stride):
    # With no priority requests, projection depends only on the signal automaton.
    native, green = project_plan(timing, phases, horizon, stride)
    return Plan(tuple(native), tuple(map(tuple, green)))


def encode_signals(observations, cfg):
    """Pad only movements. Each intersection has its own native phase mask."""
    rows = [encode(obs, cfg)[0] for obs in observations]
    width = max(len(obs.queues) for obs in observations)
    batch = {}
    for name in (
        "movement_features",
        "phase_movements",
        "phase_mask",
        "movement_mask",
        "initial_permission",
        "movement_index",
        "vehicle_features",
    ):
        tensors = []
        for row in rows:
            value = row[name]
            extra = width - row["movement_mask"].shape[1]
            if extra and name == "movement_features":
                value = pad(value, (0, 0, 0, extra))
            elif extra and name in ("movement_mask", "phase_movements", "initial_permission"):
                value = pad(value, (0, extra))
            tensors.append(value)
        batch[name] = torch.cat(tensors)
    return batch


@torch.inference_mode()
def sample_phases(model, observations, generator, samples):
    cfg = model.config
    if any(obs.vehicles or obs.priors for obs in observations):
        raise ValueError("The local policy expects empty vehicle and task inputs")
    batch = encode_signals(observations, cfg)
    permission = batch["initial_permission"]
    report = permission.new_zeros(len(observations), 1, 2)
    tokens = model._road_tokens(batch, permission, report, batch["movement_mask"])
    # All candidates use the mainline projector at every reverse step. Only
    # automaton outputs are cached, never sampled decisions or neural features.
    timing = [replace(o, now=0, id="", queues=()) for o in observations]

    def plans(rows):
        return [
            empty_plan(timing[i // samples], tuple(row), cfg.horizon, cfg.signal_stride)
            for i, row in enumerate(rows)
        ]

    def projector(noisy):
        return noisy.new_tensor([plan.phases for plan in plans(noisy.tolist())]), None

    inputs = [tokens, batch["phase_mask"], batch["movement_mask"], batch["phase_movements"]]
    phases = model.signal.sample(
        *(v.repeat_interleave(samples, dim=0) for v in inputs), generator, projector, cfg.project_each_step
    )
    proposals = plans(phases.tolist())
    selected = {}
    for i, obs in enumerate(observations):
        group = proposals[i * samples : (i + 1) * samples]
        best = min(group, key=lambda plan: road_score(obs, (), plan, {}, {}))
        selected[obs.id] = best.phases[0]
    return selected


@contextmanager
def install(dest):
    """Batch regular traffic signals in the same diffusion model as mission requests."""
    from traci import constants as tc

    from .radio_control import RadioControl

    original_bind = RadioControl.bind
    stats = Counter()
    calls = Counter()
    cache = {}
    started = perf_counter()
    generator = torch.Generator()

    class LocalSignalService:
        def __init__(self, conn, signals):
            self.conn, self.signals = conn, signals
            self.halt = tc.LAST_STEP_VEHICLE_HALTING_NUMBER
            lanes = {lane for turns in signals.movement_lanes.values() for turn in turns for lane in turn}
            for lane in sorted(lanes):
                conn.lane.subscribe(lane, (self.halt,))

        def refresh(self, now):
            signals = self.signals
            cache.clear()
            ready = [
                tls for tls in signals.greens if signals.acquire(tls, now) and tls not in signals.clearing
            ]
            generate(self, ready, now)

        def choose(self, tls, now):
            stats["background_calls"] += 1
            current = self.signals.active[tls]
            if tls not in cache or cache[tls][:2] != (now, current):
                # Maximum-green expiry can fall between two five-second decisions.
                generate(self, [tls], now)
                stats["between_refresh_calls"] += 1
            stats["diffusion_calls"] += 1
            calls[tls] += 1
            return cache[tls][2]

    def bind(radio, *args, **kwargs):
        original_bind(radio, *args, **kwargs)
        service = radio.background.__self__
        if not isinstance(service, LocalSignalService):
            raise RuntimeError("Unexpected background service")
        service.model = radio.controller.model
        service.samples = radio.controller.samples
        # Use an independent stream so normal traffic does not advance the
        # random numbers used by existing emergency decisions.
        generator.manual_seed(radio.args.seed + 1_000_000)
        stats.update(
            candidates_per_call=service.samples, diffusion_steps=service.model.config.diffusion_steps
        )

    def generate(service, lights, now):
        if not lights:
            return
        start = perf_counter()
        signals = service.signals
        states = service.conn.lane.getAllSubscriptionResults()
        obs = []
        for tls in lights:
            queues = tuple(
                sum(states[lane][service.halt] for lane in lanes) for lanes in signals.movement_lanes[tls]
            )
            obs.append(
                JunctionInput(
                    tls,
                    now,
                    tuple(signals.greens[tls]),
                    signals.active[tls],
                    now - signals.start[tls],
                    queues,
                    (),
                    signals.min_green,
                    signals.max_green,
                    signals.yellow,
                    signals.all_red,
                )
            )
        chosen = sample_phases(service.model, obs, generator, service.samples)
        cache.update({o.id: (now, o.current, chosen[o.id]) for o in obs})
        stats.update(batches=1, generated_signals=len(obs), inference_seconds=perf_counter() - start)

    with patch.object(RadioControl, "bind", bind):
        yield LocalSignalService
    audit = dict(
        schema=1,
        controller="full_diffusion",
        by_tls=dict(calls),
        wall_seconds=perf_counter() - started,
        **stats,
    )
    (dest / "full_diffusion_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
