"""Bidirectional exchange of signal windows and vehicle crossing predictions."""

import torch
from torch import nn
from torch.nn import functional as F

from .models import CoupledDiffusionModel, _masked_mean, _position, _randn_like


def first_window(permission):
    """Per movement, [valid, opening bin, exclusive closing bin], both times normalized."""
    green = permission.detach() > 0.5
    b, horizon, m = green.shape
    h = torch.arange(horizon, device=green.device)[None, :, None]
    start = torch.where(green, h, horizon).amin(1)
    end = torch.where((h >= start[:, None]) & ~green, h, horizon).amin(1)
    valid = start < horizon
    values = torch.stack(
        (valid, torch.where(valid, start, 0) / horizon, torch.where(valid, end, 0) / horizon), -1
    ).to(permission)
    return values


def expand_window(message, horizon):
    start, end = ((message[:, :, i] * horizon).round().long() for i in (1, 2))
    h = torch.arange(horizon, device=message.device)[None, :, None]
    return ((message[:, None, :, 0] > 0.5) & (h >= start[:, None]) & (h < end[:, None])).to(message)


def crossing_report(accelerations, batch, config):
    """Per vehicle, [valid, normalized first entry bin]. No continuous trajectory is sent."""
    speed = batch["initial_speed"]
    position = torch.zeros_like(speed)
    stamps = torch.full_like(speed, config.horizon)
    for h in range(config.horizon):
        after = (speed + accelerations[..., h].detach() * config.dt).clamp(0.0, config.max_speed)
        position = position + (speed + after) * (0.5 * config.dt)
        stamps = torch.where(
            (stamps == config.horizon) & (position >= batch["distance_to_stop"]), h, stamps
        )
        speed = after
    valid = stamps < config.horizon
    if "vehicle_mask" in batch:
        valid &= batch["vehicle_mask"]
    return torch.stack((valid, torch.where(valid, stamps / config.horizon, 0.0)), -1)


def road_report_features(batch, report, mm):
    """Encode valid count and earliest requested entry per movement and service grade."""
    b, m = mm.shape
    if report.shape[1] == 0:
        return report.new_zeros(b, m, 4)
    index = batch["movement_index"]
    lanes = torch.arange(m, device=index.device)[None, None, :]
    belongs = (index[..., None] == lanes) & mm[:, None] & (report[:, :, 0, None] > 0.5)
    high = batch["vehicle_features"][:, :, 3] > 0.5
    fields = []
    for grade in (high, ~high):
        keep = belongs & grade[..., None]
        count = keep.sum(1)
        earliest = torch.where(keep, report[:, :, 1, None], 1.0).amin(1)
        fields.extend((count, torch.where(count > 0, earliest, 0.0)))
    return torch.stack(fields, -1).to(report)


class SummaryModel(CoupledDiffusionModel):
    downlink = True
    uplink = False

    def __init__(self, config):
        super().__init__(config)
        d = config.hidden_dim
        del self.intent_encoder.peer_projection, self.intent_encoder.peer_gate
        self.road_reports = nn.Sequential(nn.Linear(4, d), nn.SiLU(), nn.Linear(d, d))
        if self.downlink:
            self.car_window = nn.Sequential(nn.Linear(3, d), nn.SiLU(), nn.Linear(d, d))

    def _input(self, batch):
        # The main encoder stores an RSU-adjusted ETA and the RSU queue length.
        # Each car can estimate its local ETA; neither private RSU feature is sent.
        features = batch["vehicle_features"].clone()
        features[:, :, 6] = (
            batch["distance_to_stop"] / batch["initial_speed"].clamp_min(1.0) / self.config.horizon
        ).clamp(0.0, 4.0)
        # The packet clock determines when actions take effect. The model masks message age.
        features[:, :, 7] = 0.0
        features[:, :, 9] = 0.0
        return dict(batch, vehicle_features=features)

    def _initial_report(self, batch):
        zeros = batch["initial_speed"].new_zeros(*batch["initial_speed"].shape, self.config.horizon)
        return crossing_report(zeros, batch, self.config)

    def _road_tokens(self, batch, permission, report, mm):
        local = self.intent_encoder(
            batch["movement_features"], permission, torch.zeros_like(permission), mm
        )
        return (local + self.road_reports(road_report_features(batch, report, mm))[:, None]) * mm[
            :, None, :, None
        ]

    def _car_input(self, permission, mm):
        b, t, m = permission.shape
        time = _position(t, self.config.hidden_dim, permission.device, permission.dtype)[None, :, None]
        if self.downlink:
            message = first_window(permission)
            decoded = expand_window(message, t)
            tokens = self.car_window(message)[:, None] + time
        else:
            # An all-open reference yields local free acceleration / gap-based following.
            # It is a private prior and is independent of every proposed signal plan.
            decoded = torch.ones_like(permission)
            tokens = time.expand(b, t, m, -1)
        return decoded, tokens * mm[:, None, :, None]

    def project_vehicle_actions(self, accelerations, permission, batch):
        if self.downlink:
            return super().project_vehicle_actions(accelerations, permission, batch)
        # No signal-based repair in the independent vehicle; SUMO still enforces
        # the actual signal, speed and lead vehicle at the execution boundary.
        s = accelerations.shape[:2]
        return dict(
            accelerations=accelerations,
            unavoidable=accelerations.new_zeros(s, dtype=torch.bool),
            vehicle_projection_status=accelerations.new_zeros(s, dtype=torch.long),
            vehicle_projection_offset=accelerations.new_zeros(s),
        )

    def training_loss(self, batch, *, rounds=None, generator=None):
        batch = self._input(batch)
        c = self.config
        rounds = c.coordination_rounds if rounds is None else rounds
        if rounds < 1:
            raise ValueError("coordination rounds must be positive")
        pm, mm, vm = self._masks(batch)
        target = self.vehicle.normalize(batch["target_accelerations"])
        labels = batch["target_phases"].long()
        permission, _ = self._initial(batch, pm)
        report = self._initial_report(batch)
        losses = {
            k: target.new_zeros(())
            for k in ("phase", "vehicle", "alignment", "permission_supervision", "entry_supervision")
        }
        for _ in range(rounds):
            step = torch.randint(
                1, c.diffusion_steps + 1, (target.shape[0],), device=target.device, generator=generator
            )
            road = self._road_tokens(batch, permission, report, mm)
            y = self.signal.q_sample(labels, step, pm, generator)
            logits = self.signal(y, step, road, pm, mm, batch["phase_movements"])
            permission = self.permission_from_probabilities(logits.softmax(-1), batch)
            teacher = batch.get("target_permission", permission.detach()).to(permission)
            decoded, car = self._car_input(teacher, mm)
            noise = _randn_like(target, generator)
            noisy = self.vehicle.q_sample(target, step, noise)
            pred = self.vehicle(noisy, step, car, batch["vehicle_features"], mm, batch["movement_index"])
            clean = self.vehicle.predict_clean(
                noisy, step, pred, self.vehicle.window_reference(batch, decoded)
            )
            actions = self.vehicle.denormalize(clean.clamp(-1, 1))
            entry = self.entry_profile(actions, batch)
            losses["phase"] += F.cross_entropy(logits.transpose(1, 2), labels) / rounds
            losses["vehicle"] += _masked_mean((clean - target).square(), vm[..., None]) / rounds
            if self.downlink:
                losses["alignment"] += self.alignment_loss(entry, decoded, mm) / rounds
            if "target_permission" in batch:
                losses["permission_supervision"] += (
                    _masked_mean(
                        (permission - teacher).square(), mm[:, None] & (teacher.sum(-1, keepdim=True) > 0)
                    )
                    / rounds
                )
            if "target_entry" in batch:
                losses["entry_supervision"] += (
                    _masked_mean((entry - batch["target_entry"].to(entry)).square(), mm[:, None]) / rounds
                )
            if self.uplink:
                report = crossing_report(actions, batch, c)
        total = (
            losses["phase"]
            + losses["vehicle"]
            + c.alignment_weight * losses["alignment"]
            + c.permission_supervision_weight * losses["permission_supervision"]
            + c.entry_supervision_weight * losses["entry_supervision"]
        )
        return dict(total=total, **losses)

    def _sample_car(self, batch, car, decoded, mm, vm, guidance_scale, generator, project_vehicle):
        c = self.config
        ref = self.vehicle.window_reference(batch, decoded)
        x = torch.randn((*vm.shape, c.horizon), device=decoded.device, generator=generator)
        for k in range(c.diffusion_steps, 0, -1):
            step = torch.full((x.shape[0],), k, device=x.device, dtype=torch.long)
            p = self.vehicle(x, step, car, batch["vehicle_features"], mm, batch["movement_index"])
            clean = self.vehicle.predict_clean(x, step, p, ref).clamp(-1, 1)
            if guidance_scale and self.downlink and vm.shape[1]:
                with torch.enable_grad():
                    v = clean.detach().requires_grad_(True)
                    error = self.alignment_loss(
                        self.entry_profile(self.vehicle.denormalize(v), batch), decoded, mm
                    )
                    (gradient,) = torch.autograd.grad(error, v)
                clean = (clean - guidance_scale * gradient).clamp(-1, 1)
            ab, prev, a = self.vehicle.alpha_bar[k], self.vehicle.alpha_bar[k - 1], self.vehicle.alpha[k]
            mean = (prev.sqrt() * (1 - a) * clean + a.sqrt() * (1 - prev) * x) / (1 - ab)
            x = (
                mean + ((1 - prev) / (1 - ab) * (1 - a)).sqrt() * _randn_like(x, generator)
                if k > 1
                else clean
            )
        raw = self.vehicle.denormalize(x.clamp(-1, 1)) * vm[..., None]
        if project_vehicle:
            repair = self.project_vehicle_actions(raw, decoded, batch)
        else:
            repair = dict(accelerations=raw, unavoidable=torch.zeros_like(vm))
        # The same physical conversion and timing boundary applies in all arms.
        entry, per_vehicle = self.entry_profile(repair["accelerations"], batch, return_per_vehicle=True)
        return raw, repair, entry, per_vehicle

    @torch.no_grad()
    def sample(
        self,
        batch,
        *,
        rounds=None,
        guidance_scale=0.0,
        phase_projector=None,
        generator=None,
        initial_accelerations=None,
        project_each_step=None,
        return_trace=False,
        project_vehicle=False,
    ):
        batch = self._input(batch)
        c = self.config
        rounds = c.coordination_rounds if rounds is None else rounds
        if rounds < 1 or guidance_scale < 0:
            raise ValueError("invalid sampling arguments")
        pm, mm, vm = self._masks(batch)
        permission, _ = self._initial(batch, pm, initial_accelerations)
        report = self._initial_report(batch)
        for _ in range(rounds):
            road_report = report
            road = self._road_tokens(batch, permission, road_report, mm)
            phases = self.signal.sample(
                road,
                pm,
                mm,
                batch["phase_movements"],
                generator,
                phase_projector,
                c.project_each_step if project_each_step is None else project_each_step,
            )
            if phase_projector is None:
                permission = self.permission_from_probabilities(
                    F.one_hot(phases, c.num_phases).to(road), batch
                )
            else:
                phases, greens = phase_projector(phases)
                permission = torch.as_tensor(greens, device=road.device, dtype=road.dtype)
                phases = torch.as_tensor(phases, device=road.device, dtype=torch.long)
            decoded, car = self._car_input(permission, mm)
            raw, repair, entry, per_vehicle = self._sample_car(
                batch, car, decoded, mm, vm, guidance_scale, generator, project_vehicle
            )
            if self.uplink:
                report = crossing_report(repair["accelerations"], batch, c)
        return dict(
            phases=phases,
            permission=permission,
            road_report=road_report,
            window=first_window(permission),
            raw_accelerations=raw,
            entry=entry,
            entry_per_vehicle=per_vehicle,
            **repair,
        )


class TwoWayModel(SummaryModel):
    uplink = True


def _car_score(v, actions, received):
    distance, speed = v.distance, v.speed
    horizon = len(actions)
    for h, accel in enumerate(actions):
        after = min(12.0, max(0.0, speed + accel))
        distance -= (speed + after) * 0.5
        speed = after
        if distance <= 0:
            missed = received is not None and not (
                received[0] and round(received[1] * horizon) <= h < round(received[2] * horizon)
            )
            return int(missed), h + 1 + (12.0 - speed) / 4.0
    return 0, horizon + distance / 6.0 + (12.0 - speed) / 3.0
