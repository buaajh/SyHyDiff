"""Shared signal diffusion with task-conditioned affine modulation."""

import torch
from torch import nn
from torch.nn import functional as F

from .ac_features import TRAFFIC_FIELDS
from .extended_intents import TwoWayModel, road_report_features
from .models import _masked_mean


class SignalModel(TwoWayModel):
    def __init__(self, config):
        super().__init__(config)
        width = config.hidden_dim
        self.intent_encoder.input = nn.Linear(config.movement_features + len(TRAFFIC_FIELDS) + 2, width)
        self.empty_task = nn.Parameter(torch.zeros(width))
        self.film = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, 2 * width))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def _road_tokens(self, batch, permission, report, mm):
        features = batch["movement_features"]
        traffic = batch.get("traffic")
        if traffic is None:
            # A zero validity field marks unavailable lane observations.
            traffic = features.new_zeros(len(features), mm.shape[1], len(TRAFFIC_FIELDS))
        combined = torch.cat((features, traffic[:, None].expand(-1, features.shape[1], -1, -1)), -1)
        local = self.intent_encoder(combined, permission, torch.zeros_like(permission), mm)
        reports = road_report_features(batch, report, mm)
        tokens = local + self.road_reports(reports)[:, None]
        requests = features[..., 4:8]
        active = (requests.abs().sum((1, 2, 3)) + reports.abs().sum((1, 2))) > 0
        gate = active[:, None, None, None]
        tokens = tokens + (~gate) * self.empty_task
        context = torch.cat((requests, reports[:, None].expand_as(requests)), -1)
        scale, shift = self.film(context).chunk(2, -1)
        tokens = tokens + gate * (scale * tokens + shift)
        return tokens * mm[:, None, :, None]

    def local_loss(self, batch, generator):
        """Regular examples supply phase and green-permission supervision only."""
        cfg = self.config
        pm, mm = batch["phase_mask"], batch["movement_mask"]
        target = batch["target_phases"]
        context = batch["initial_permission"]
        tokens = self._road_tokens(batch, context, context.new_zeros(len(target), 1, 2), mm)
        step = torch.randint(1, cfg.diffusion_steps + 1, (len(target),), generator=generator)
        noisy = self.signal.q_sample(target, step, pm, generator)
        logits = self.signal(noisy, step, tokens, pm, mm, batch["phase_movements"])
        phase = F.cross_entropy(logits.transpose(1, 2), target)
        green = self.permission_from_probabilities(logits.softmax(-1), batch)
        reference = batch["target_permission"]
        valid = mm[:, None] & (reference.sum(-1, keepdim=True) > 0)
        permission = _masked_mean((green - reference).square(), valid)
        return phase + cfg.permission_supervision_weight * permission
