"""Same causal traffic snapshot for every regular, cloud and radio signal decision."""

import json
from contextlib import contextmanager
from types import MethodType
from unittest.mock import patch

import torch
from torch.nn.utils.rnn import pad_sequence

from .ac_features import TrafficFeatures
from .ac_model import SignalModel
from .models import ModelConfig


def load_checkpoint(weights, road):
    """Validate the network identity before restoring the shared signal and vehicle model."""
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if set(checkpoint) != {"road", "config", "model"} or checkpoint["road"] != road:
        raise ValueError(f"Expected a SyHyDiff inference checkpoint for {road}")
    return checkpoint


def build_model(checkpoint):
    model = SignalModel(ModelConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()


@contextmanager
def install(dest, weights):
    from . import adaptive_policy, full_diffusion
    from .adaptive_kinematic import (
        entry_profile,
        project_vehicle_actions,
        window_reference,
    )
    from .radio_control import RadioControl

    road = json.loads((dest / "case.json").read_bytes())["network"]
    checkpoint = load_checkpoint(weights, road)
    counts = dict(
        background_encodings=0,
        emergency_encodings=0,
        with_vehicle=0,
        without_vehicle=0,
        emergency_token_calls=0,
        mapped_movements=0,
        observed_movements=0,
        unmapped_movements=0,
    )

    def load_model(path, seed):
        if path.resolve() != weights.resolve():
            raise ValueError("Unexpected policy checkpoint")
        torch.manual_seed(seed)
        model = build_model(checkpoint)
        model.vehicle.window_reference = MethodType(window_reference, model.vehicle)
        model.entry_profile = MethodType(entry_profile, model)
        model.project_vehicle_actions = MethodType(project_vehicle_actions, model)
        original_tokens = model._road_tokens

        def audited_tokens(batch, *args):
            if "traffic" not in batch:
                raise ValueError("Missing traffic input to road diffusion")
            if "initial_speed" in batch:  # local encode_signals omits vehicle-only fields
                counts["emergency_token_calls"] += 1
            return original_tokens(batch, *args)

        model._road_tokens = audited_tokens
        return model

    with full_diffusion.install(dest) as signal_service:
        original_bind = RadioControl.bind
        original_start = RadioControl.start
        original_encode = full_diffusion.encode_signals
        # Keep the vehicle encoder's approach speed limits.
        original_priority = adaptive_policy.encode
        features, lane = None, None
        cache, mapping = {}, {}

        def bind(radio, *args, **kwargs):
            nonlocal features, lane
            original_bind(radio, *args, **kwargs)
            features = TrafficFeatures(radio.conn, radio.signals)
            lane = radio.conn.lane
            for tls, links in features.links.items():
                mapping[tls] = tuple(bool(group) for group in links)

        def snapshot(obs, states=None):
            last = cache.get(obs.id)
            if last is not None and last[0] == obs.now:
                return last[1]
            if states is None:
                states = lane.getAllSubscriptionResults()
            values = features.read(obs.id, states)
            if len(values) != len(obs.queues) or any(
                bool(row[-1]) != mapped for row, mapped in zip(values, mapping[obs.id])
            ):
                raise ValueError(f"Incomplete lane data at {obs.id}/{obs.now}")
            tensor = torch.tensor(values, dtype=torch.float32)
            cache[obs.id] = (obs.now, tensor)
            return tensor

        def start(radio, junction, cycle):
            # Freeze the same local observation as the queue vector at the
            # decision epoch. An upload may arrive one physical tick later.
            snapshot(junction)
            return original_start(radio, junction, cycle)

        def encode(observations, config):
            batch = original_encode(observations, config)
            states = lane.getAllSubscriptionResults()
            rows = [snapshot(obs, states) for obs in observations]
            batch["traffic"] = pad_sequence(rows, batch_first=True)
            counts["background_encodings"] += len(rows)
            return batch

        def priority(obs, config):
            batch, vehicles = original_priority(obs, config)
            if vehicles and (obs.id not in cache or cache[obs.id][0] != obs.now):
                raise ValueError(f"No time-aligned RSU snapshot at {obs.id}/{obs.now}")
            values = snapshot(obs)
            batch["traffic"] = values.unsqueeze(0)
            valid = int(values[:, -1].sum().item())
            if not valid or not torch.isfinite(values).all():
                raise ValueError(f"Invalid priority traffic data at {obs.id}/{obs.now}")
            counts["emergency_encodings"] += 1
            counts["with_vehicle" if vehicles else "without_vehicle"] += 1
            counts["observed_movements"] += valid
            counts["mapped_movements"] += sum(mapping[obs.id])
            counts["unmapped_movements"] += len(obs.queues) - sum(mapping[obs.id])
            return batch, vehicles

        with (
            patch.object(RadioControl, "bind", bind),
            patch.object(RadioControl, "start", start),
            patch.object(adaptive_policy, "encode", priority),
            patch.object(full_diffusion, "encode_signals", encode),
        ):
            yield load_model, signal_service
    path = dest / "full_diffusion_audit.json"
    audit = json.loads(path.read_bytes())
    audit["traffic_audit"] = counts
    path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
