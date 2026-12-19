"""Small, independent signal/vehicle diffusion models.

Time in ``movement_features`` and vehicle actions is in ``dt`` seconds. Signal
actions span ``signal_stride`` time bins. A shared intent encoder is called by
both branches; the signal's permission and each vehicle's differentiable entry
prediction are exchanged after every coordination round. Finite rounds are a
heuristic refinement, not a convergence or safety guarantee. Only the external
phase projector represents the executable signal automaton.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class ModelConfig:
    horizon: int = 15
    signal_stride: int = 5
    num_phases: int = 16
    movement_features: int = 8
    vehicle_features: int = 10
    hidden_dim: int = 32
    attention_heads: int = 4
    diffusion_steps: int = 8
    coordination_rounds: int = 2
    dt: float = 1.0
    min_acceleration: float = -3.4
    max_acceleration: float = 1.9
    max_speed: float = 12.0
    entry_temperature: float = 1.0
    alignment_weight: float = 1.0
    permission_supervision_weight: float = 0.2
    entry_supervision_weight: float = 0.2
    project_each_step: bool = True
    vehicle_prediction: str = "epsilon"
    vehicle_residual_scale: float = 0.0

    def __post_init__(self):
        if self.vehicle_prediction not in {"epsilon", "clean"}:
            raise ValueError("vehicle_prediction must be epsilon or clean")
        if not 0 <= self.vehicle_residual_scale <= 1 or (
            self.vehicle_residual_scale and self.vehicle_prediction != "clean"
        ):
            raise ValueError("vehicle_residual_scale must be in [0,1] and requires clean prediction")
        if self.vehicle_residual_scale and (
            self.min_acceleration >= 0 or self.max_acceleration <= 0 or self.vehicle_features < 3
        ):
            raise ValueError("window reference requires braking, acceleration and a leader-gap feature")
        for key in (
            "horizon",
            "signal_stride",
            "num_phases",
            "hidden_dim",
            "attention_heads",
            "diffusion_steps",
            "coordination_rounds",
        ):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive")
        if self.hidden_dim % self.attention_heads:
            raise ValueError("hidden_dim must be divisible by attention_heads")
        if self.min_acceleration >= self.max_acceleration:
            raise ValueError("acceleration bounds are reversed")
        if self.dt <= 0 or self.entry_temperature <= 0 or self.max_speed <= 0:
            raise ValueError("dt, entry_temperature and max_speed must be positive")

    @property
    def signal_horizon(self) -> int:
        return math.ceil(self.horizon / self.signal_stride)


def _position(length: int, width: int, device, dtype) -> Tensor:
    pos = torch.arange(length, device=device, dtype=dtype)[:, None]
    freq = torch.exp(torch.arange(0, width, 2, device=device, dtype=dtype) * (-math.log(10000.0) / width))
    out = torch.zeros(length, width, device=device, dtype=dtype)
    out[:, 0::2] = torch.sin(pos * freq)
    out[:, 1::2] = torch.cos(pos * freq[: out[:, 1::2].shape[1]])
    return out


def _randn_like(x: Tensor, generator=None) -> Tensor:
    return torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)


def _masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    mask = torch.broadcast_to(mask, x.shape).to(x.dtype)
    return (x * mask).sum() / mask.sum().clamp_min(1)


def _safe_attention_mask(mask: Tensor) -> Tensor:
    """Avoid all-masked softmax; callers zero unavailable tokens separately."""
    padding = ~mask.bool()
    padding = padding.clone()
    padding[padding.all(-1), 0] = False
    return padding


class SharedIntentEncoder(nn.Module):
    """One learnable movement/time interface shared by both agent types."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.input = nn.Linear(config.movement_features + 2, config.hidden_dim)
        self.peer_projection = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        self.peer_gate = nn.Linear(2 * config.hidden_dim, config.hidden_dim)
        layer = nn.TransformerEncoderLayer(
            config.hidden_dim,
            config.attention_heads,
            2 * config.hidden_dim,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(config.hidden_dim)

    def forward(
        self,
        features: Tensor,
        permission: Tensor,
        entry: Tensor,
        movement_mask: Tensor,
        condition: Tensor | None = None,
    ) -> Tensor:
        b, t, m, _ = features.shape
        x = self.input(torch.cat((features, permission[..., None], entry[..., None]), -1))
        if condition is not None:
            if condition.shape != x.shape:
                raise ValueError("peer latent must have shape [B,T,M,hidden_dim]")
            gate = torch.sigmoid(self.peer_gate(torch.cat((x, condition), -1)))
            x = x + gate * self.peer_projection(condition)
        x = x + _position(t, x.shape[-1], x.device, x.dtype)[None, :, None]
        valid = movement_mask[:, None].expand(b, t, m)
        x = x * valid[..., None]
        x = self.encoder(x.flatten(1, 2), src_key_padding_mask=_safe_attention_mask(valid.flatten(1)))
        return self.norm(x).reshape(b, t, m, -1) * valid[..., None]


class CategoricalPhaseDiffusion(nn.Module):
    """Uniform categorical forward transitions and their exact mixture posterior.

    x0 logits are predicted by a conditional temporal Transformer. All forward
    and reverse transitions have support only on phase_mask; padding phase IDs
    never become noised tokens. This is categorical diffusion, not rounded
    Gaussian noise over phase numbers.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.step_embedding = nn.Embedding(config.diffusion_steps + 1, config.hidden_dim)
        layer = nn.TransformerDecoderLayer(
            config.hidden_dim,
            config.attention_heads,
            2 * config.hidden_dim,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerDecoder(layer, 2)
        self.output = nn.Sequential(
            nn.Linear(2 * config.hidden_dim, config.hidden_dim), nn.SiLU(), nn.Linear(config.hidden_dim, 1)
        )
        # Last forward transition is exactly uniform, matching sampling's prior.
        beta = torch.linspace(0.05, 0.6, config.diffusion_steps)
        beta[-1] = 1.0
        alpha = torch.cat((torch.ones(1), 1 - beta))
        self.register_buffer("alpha", alpha)
        self.register_buffer("alpha_bar", alpha.cumprod(0))

    @staticmethod
    def prior(phase_mask: Tensor) -> Tensor:
        if not phase_mask.bool().any(-1).all():
            raise ValueError("every batch item needs at least one legal phase")
        return phase_mask.float() / phase_mask.sum(-1, keepdim=True)

    def q_probs(self, clean: Tensor, step: Tensor, phase_mask: Tensor) -> Tensor:
        prior = self.prior(phase_mask).to(self.alpha_bar.dtype)
        if not phase_mask.gather(1, clean).all():
            raise ValueError("target_phases contains a masked phase")
        ab = self.alpha_bar[step][:, None, None]
        return ab * F.one_hot(clean, self.config.num_phases) + (1 - ab) * prior[:, None]

    def q_sample(self, clean: Tensor, step: Tensor, phase_mask: Tensor, generator=None) -> Tensor:
        p = self.q_probs(clean, step, phase_mask)
        return torch.multinomial(p.flatten(0, 1), 1, generator=generator).reshape(clean.shape)

    def reverse_probs(
        self, noisy: Tensor, step: Tensor, clean_logits: Tensor, phase_mask: Tensor
    ) -> Tensor:
        """Sum q(x[t-1]|x[t],x[0]) over predicted categorical x[0]."""
        u = self.prior(phase_mask)[:, None].to(clean_logits)
        p0 = clean_logits.masked_fill(~phase_mask[:, None], -torch.inf).softmax(-1)
        one = F.one_hot(noisy, self.config.num_phases).to(p0)
        ab = self.alpha_bar[step][:, None, None]
        previous = self.alpha_bar[step - 1][:, None, None]
        a = self.alpha[step][:, None, None]
        # For legal tokens u[k]=1/(number of legal phases).
        uk = u.expand_as(one).gather(-1, noisy[..., None])
        weights = p0 / (ab * one + (1 - ab) * uk).clamp_min(1e-12)
        likelihood = a * one + (1 - a) * uk
        posterior = likelihood * (previous * weights + (1 - previous) * u * weights.sum(-1, keepdim=True))
        posterior = posterior * phase_mask[:, None]
        return posterior / posterior.sum(-1, keepdim=True).clamp_min(1e-12)

    def forward(
        self,
        noisy: Tensor,
        step: Tensor,
        intent: Tensor,
        phase_mask: Tensor,
        movement_mask: Tensor,
        phase_movements: Tensor,
    ) -> Tensor:
        # Candidate identity is its native movement service pattern, not an
        # arbitrary phase number. Bin-specific context preserves timing.
        stride = self.config.signal_stride
        bins = torch.stack(
            [intent[:, i : i + stride].mean(1) for i in range(0, intent.shape[1], stride)], 1
        )
        service = phase_movements.to(intent) * movement_mask[:, None]
        candidate = torch.einsum("bsmd,bpm->bspd", bins, service)
        candidate = candidate / service.sum(-1)[:, None, :, None].clamp_min(1.0)
        current = candidate.gather(
            2, noisy[:, :, None, None].expand(-1, -1, 1, candidate.shape[-1])
        ).squeeze(2)
        x = current + self.step_embedding(step)[:, None]
        x = x + _position(x.shape[1], x.shape[2], x.device, x.dtype)[None]
        valid = movement_mask[:, None].expand(intent.shape[:3]).flatten(1)
        x = self.transformer(x, intent.flatten(1, 2), memory_key_padding_mask=_safe_attention_mask(valid))
        query = x[:, :, None].expand_as(candidate)
        return (
            self.output(torch.cat((query, candidate), -1))
            .squeeze(-1)
            .masked_fill(~phase_mask[:, None], -torch.inf)
        )

    def sample(
        self,
        intent: Tensor,
        phase_mask: Tensor,
        movement_mask: Tensor,
        phase_movements: Tensor,
        generator=None,
        phase_projector=None,
        project_each_step=False,
    ) -> Tensor:
        b = intent.shape[0]
        x = torch.multinomial(
            self.prior(phase_mask), self.config.signal_horizon, replacement=True, generator=generator
        )
        for k in range(self.config.diffusion_steps, 0, -1):
            step = torch.full((b,), k, device=x.device, dtype=torch.long)
            logits = self(x, step, intent, phase_mask, movement_mask, phase_movements)
            p = self.reverse_probs(x, step, logits, phase_mask)
            x = torch.multinomial(p.flatten(0, 1), 1, generator=generator).reshape_as(x)
            if project_each_step and phase_projector is not None:
                # This constrains an already sampled categorical sequence; it
                # changes the exact reverse distribution, deliberately. No
                # Gaussian latent or probability array is sent to the projector.
                projected, _ = phase_projector(x)
                x = torch.as_tensor(projected, device=x.device, dtype=torch.long)
                if x.shape != (b, self.config.signal_horizon):
                    raise ValueError("phase_projector returned incorrect phase shape")
                if torch.any((x < 0) | (x >= self.config.num_phases)) or not phase_mask.gather(1, x).all():
                    raise ValueError("phase_projector returned an invalid phase")
        return x


class ContinuousVehicleDiffusion(nn.Module):
    """Temporal U-Net with cross-attention to shared movement/time intents."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        d = config.hidden_dim
        self.input = nn.Conv1d(1, d, 3, padding=1)
        self.vehicle_condition = nn.Linear(config.vehicle_features, d)
        self.step_embedding = nn.Embedding(config.diffusion_steps + 1, d)
        self.skip_block = nn.Sequential(nn.Conv1d(d, d, 3, padding=1), nn.SiLU())
        self.down = nn.Conv1d(d, 2 * d, 3, stride=2, padding=1)
        self.memory = nn.Linear(d, 2 * d)
        self.cross_attention = nn.MultiheadAttention(
            2 * d, config.attention_heads, dropout=0.0, batch_first=True
        )
        self.middle_norm = nn.LayerNorm(2 * d)
        self.up = nn.Conv1d(2 * d, d, 3, padding=1)
        self.output = nn.Sequential(nn.SiLU(), nn.Conv1d(d, d, 3, padding=1), nn.SiLU(), nn.Conv1d(d, 1, 1))
        times = torch.linspace(0, 1, config.diffusion_steps + 1)
        abar = torch.cos((times + 0.008) / 1.008 * math.pi / 2).square()
        abar = abar / abar[0]
        beta = (1 - abar[1:] / abar[:-1]).clamp(0.0001, 0.999)
        alpha = torch.cat((torch.ones(1), 1 - beta))
        self.register_buffer("alpha", alpha)
        self.register_buffer("alpha_bar", alpha.cumprod(0))

    def normalize(self, action: Tensor) -> Tensor:
        c = self.config
        return 2 * (action - c.min_acceleration) / (c.max_acceleration - c.min_acceleration) - 1

    def denormalize(self, action: Tensor) -> Tensor:
        c = self.config
        return c.min_acceleration + (action + 1) * 0.5 * (c.max_acceleration - c.min_acceleration)

    def q_sample(self, clean: Tensor, step: Tensor, noise: Tensor) -> Tensor:
        ab = self.alpha_bar[step][:, None, None]
        return ab.sqrt() * clean + (1 - ab).sqrt() * noise

    def window_reference(self, batch, permission: Tensor) -> Tensor | None:
        """Normalized acceleration reference from this vehicle's proposed green.

        Select the first permitted, kinematically reachable one-second entry
        bin. Intercept its midpoint or brake toward a stop when it is absent.
        The caller still applies the environment's signal and car-following
        execution rules. No expert labels or future observations are queried.
        """
        c = self.config
        if not c.vehicle_residual_scale:
            return None
        speed = batch["initial_speed"].clamp(0, c.max_speed)
        remaining = batch["distance_to_stop"]
        movements = batch["movement_index"]
        b, t, m = permission.shape
        index = movements.clamp(0, m - 1)
        own_green = permission.transpose(1, 2).gather(1, index[..., None].expand(-1, -1, t)) > 0.5
        own_green &= (movements >= 0)[..., None] & (movements < m)[..., None]
        gap = batch["vehicle_features"][:, :, 2] * 100.0
        leader_cap = ((gap - 2.0) / 1.5).clamp_min(0.0)

        # Last-following observation is held for two seconds. Its effect on
        # the first reachable bin must be consistent with the rollout itself.
        def limit_next(current, target, h):
            if h < 2:
                target = torch.where(gap < 8.0, torch.minimum(target, leader_cap), target)
            dv = (target - current).clamp(c.min_acceleration * c.dt, c.max_acceleration * c.dt)
            return (current + dv).clamp(0.0, c.max_speed)

        fast = speed
        distance = torch.zeros_like(remaining)
        forecast = []
        for h in range(t):
            nxt = limit_next(fast, fast + c.max_acceleration * c.dt, h)
            distance = distance + 0.5 * (fast + nxt) * c.dt
            forecast.append(distance)
            fast = nxt
        reachable = torch.stack(forecast, -1) >= remaining[..., None]
        slots = torch.arange(t, device=speed.device)
        first = torch.where(reachable, slots, t).amin(-1)
        target_bin = torch.where(reachable & own_green, slots, t).amin(-1)
        actions = []
        brake = -c.min_acceleration
        for h in range(t):
            seconds = ((target_bin - h + 0.5) * c.dt).clamp_min(0.5 * c.dt)
            intercept_accel = (2 * (remaining - speed * seconds) / seconds.square()).clamp(
                c.min_acceleration, c.max_acceleration
            )
            cruise = speed + intercept_accel * c.dt
            free = speed + c.max_acceleration * c.dt
            cruise = torch.where((target_bin == first) | (h >= target_bin), free, cruise)
            # One-step displacement plus v_next^2/(2*b) must fit before
            # the line. A one-metre margin covers discrete braking near rest.
            half = 0.5 * brake * c.dt
            stop = (
                (half**2 + 2 * brake * (remaining - 1.0 - 0.5 * speed * c.dt)).clamp_min(0.0).sqrt() - half
            ).clamp_min(0.0)
            target = torch.where(target_bin < t, cruise, stop)
            nxt = limit_next(speed, torch.where(remaining <= 0.0, free, target), h)
            actions.append((nxt - speed) / c.dt)
            remaining = remaining - 0.5 * (nxt + speed) * c.dt
            speed = nxt
        return self.normalize(torch.stack(actions, -1))

    def predict_clean(
        self, noisy: Tensor, step: Tensor, prediction: Tensor, reference: Tensor | None = None
    ) -> Tensor:
        if reference is not None:
            return (reference + self.config.vehicle_residual_scale * prediction.tanh()).clamp(-1, 1)
        if self.config.vehicle_prediction == "clean":
            return prediction
        ab = self.alpha_bar[step][:, None, None]
        return (noisy - (1 - ab).sqrt() * prediction) / ab.sqrt().clamp_min(1e-6)

    def forward(
        self,
        noisy: Tensor,
        step: Tensor,
        intent: Tensor,
        vehicle_features: Tensor,
        movement_mask: Tensor,
        movement_index: Tensor,
    ) -> Tensor:
        b, v, t = noisy.shape
        if v == 0:
            return noisy
        x = self.input(noisy.reshape(b * v, 1, t))
        cond = self.vehicle_condition(vehicle_features) + self.step_embedding(step)[:, None]
        x = self.skip_block(x + cond.reshape(b * v, -1, 1))
        skip = x
        middle = F.silu(self.down(x)).transpose(1, 2)
        # Each vehicle attends to the time tokens of its own movement. Two
        # otherwise identical vehicles turning differently receive different
        # permissions and contexts; padding/unknown movements get zero memory.
        m = intent.shape[2]
        index = movement_index.long().clamp(0, m - 1)
        valid_vehicle = (movement_index >= 0) & (movement_index < m) & movement_mask.gather(1, index)
        own = intent.permute(0, 2, 1, 3).gather(
            1, index[:, :, None, None].expand(b, v, t, intent.shape[-1])
        )
        memory = self.memory(own).reshape(b * v, t, -1) * valid_vehicle.reshape(b * v, 1, 1)
        valid = valid_vehicle.reshape(b * v, 1).expand(b * v, t)
        attended, _ = self.cross_attention(
            middle, memory, memory, key_padding_mask=_safe_attention_mask(valid), need_weights=False
        )
        middle = self.middle_norm(middle + attended).transpose(1, 2)
        # Explicit target size supports odd horizons, including T=15.
        x = self.up(F.interpolate(middle, size=t, mode="linear", align_corners=False)) + skip
        return self.output(x).reshape(b, v, t)


class CoupledDiffusionModel(nn.Module):
    """Shared-intent, finite-round bidirectional vehicle/signal refinement.

    batch required shapes:
      movement_features [B,T,M,Fm], vehicle_features [B,V,Fv],
      phase_movements [B,P,M], initial_speed/distance_to_stop/movement_index [B,V].
    optional masks: phase_mask [B,P], movement_mask [B,M], vehicle_mask [B,V].
    training labels: target_phases [B,S], target_accelerations [B,V,T]; optional
      target_permission and target_entry [B,T,M]. Accelerations use m/s^2.
    phase_projector receives an integer [B,S] sampled candidate (never Gaussian
    noise/probabilities) and returns (projected_phase, executable_permission).
    With project_each_step=True it constrains intermediate categorical samples
    as well as the final clean proposal, changing the original reverse kernel.
    """

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        self.intent_encoder = SharedIntentEncoder(self.config)
        self.signal = CategoricalPhaseDiffusion(self.config)
        self.vehicle = ContinuousVehicleDiffusion(self.config)

    def _masks(self, batch: Mapping[str, Tensor]):
        features = batch["movement_features"]
        b, t, m, f = features.shape
        if (t, f) != (self.config.horizon, self.config.movement_features) or m < 1:
            raise ValueError("movement_features shape does not match config")
        v = batch["vehicle_features"].shape[1]
        device = features.device
        pm = batch.get(
            "phase_mask", torch.ones(b, self.config.num_phases, device=device, dtype=torch.bool)
        ).bool()
        mm = batch.get("movement_mask", torch.ones(b, m, device=device, dtype=torch.bool)).bool()
        vm = batch.get("vehicle_mask", torch.ones(b, v, device=device, dtype=torch.bool)).bool()
        self.signal.prior(pm)
        if batch["phase_movements"].shape != (b, self.config.num_phases, m):
            raise ValueError("phase_movements shape must be [B,num_phases,M]")
        return pm, mm, vm

    def permission_from_probabilities(self, probabilities: Tensor, batch) -> Tensor:
        permission = torch.einsum("bsp,bpm->bsm", probabilities, batch["phase_movements"].to(probabilities))
        return permission.repeat_interleave(self.config.signal_stride, 1)[:, : self.config.horizon].clamp(
            0, 1
        )

    def entry_profile(self, accelerations: Tensor, batch, return_per_vehicle=False):
        """Differentiable soft stop-line entry density; not intersection occupancy.

        Midpoint integration uses speed-clipped states. A sigmoid crossing CDF
        is differenced between adjacent bins, keeping gradients w.r.t. actions.
        Each vehicle keeps its own movement identity before optional summation.
        """
        c = self.config
        initial = batch["initial_speed"].to(accelerations)
        v = initial
        position = torch.zeros_like(initial)
        distance = batch["distance_to_stop"].to(accelerations)
        previous = torch.sigmoid(-distance / c.entry_temperature)
        values = []
        for k in range(c.horizon):
            next_speed = (v + accelerations[..., k] * c.dt).clamp(0, c.max_speed)
            position = position + 0.5 * (v + next_speed) * c.dt
            current = torch.sigmoid((position - distance) / c.entry_temperature)
            values.append((current - previous).clamp_min(0))
            previous, v = current, next_speed
        crossing = torch.stack(values, -1)
        m = batch["movement_features"].shape[2]
        indices = batch["movement_index"].long()
        valid = (indices >= 0) & (indices < m)
        valid = valid & batch.get("vehicle_mask", torch.ones_like(valid)).bool()
        if "movement_mask" in batch:
            valid = valid & batch["movement_mask"].gather(1, indices.clamp(0, m - 1)).bool()
        identity = F.one_hot(indices.clamp(0, m - 1), m).to(accelerations) * valid[..., None]
        per_vehicle = crossing[..., None] * identity[:, :, None]
        aggregate = per_vehicle.sum(1)
        return (aggregate, per_vehicle) if return_per_vehicle else aggregate

    def alignment_loss(self, entry: Tensor, permission: Tensor, movement_mask: Tensor) -> Tensor:
        # Sum expected unpermitted crossings per scene, then average scenes.
        # Dividing by T*M would weaken the same violation on larger junctions.
        # entry is an expected count and may exceed one for multiple vehicles.
        violation = entry * (1 - permission) * movement_mask[:, None].to(entry)
        return violation.flatten(1).sum(-1).mean()

    def _initial(self, batch, phase_mask, initial_accelerations=None):
        features = batch["movement_features"]
        b, t = features.shape[:2]
        v = batch["vehicle_features"].shape[1]
        actions = initial_accelerations
        if actions is None:
            actions = batch.get("initial_accelerations", features.new_zeros(b, v, t))
        actions = actions.clamp(self.config.min_acceleration, self.config.max_acceleration)
        if "initial_permission" in batch:
            permission = batch["initial_permission"].to(features)
        else:
            probs = self.signal.prior(phase_mask)[:, None].expand(b, self.config.signal_horizon, -1)
            permission = self.permission_from_probabilities(probs, batch)
        return permission, self.entry_profile(actions, batch)

    def _feedback_mask(self, batch, vehicle_mask):
        index = batch["movement_index"]
        m = batch["movement_features"].shape[2]
        valid = vehicle_mask & (index >= 0) & (index < m)
        if "movement_mask" in batch:
            valid = valid & batch["movement_mask"].gather(1, index.long().clamp(0, m - 1)).bool()
        return valid.any(-1)[:, None, None, None]

    def _vehicle_message(self, batch, permission, entry, movement_mask, present, peer=None):
        return (
            self.intent_encoder(
                batch["movement_features"], permission, entry, movement_mask, condition=peer
            )
            * present
        )

    def _signal_context(self, batch, permission, entry, movement_mask, peer):
        return self.intent_encoder(
            batch["movement_features"], permission, entry, movement_mask, condition=peer
        )

    def _vehicle_context(self, batch, permission, entry, movement_mask, peer):
        return self.intent_encoder(
            batch["movement_features"], permission, entry, movement_mask, condition=peer
        )

    def _read_vehicle_feedback(self, initial, latest):
        return latest

    def project_vehicle_actions(
        self, accelerations: Tensor, permission: Tensor, batch
    ) -> dict[str, Tensor]:
        """Deterministic feasibility repair within a scalar acceleration family.

        Each candidate is clip(raw + offset, a_min, a_max). Positions are
        monotone in offset, so bisection finds the interval entering in each
        allowed bin. The smallest absolute feasible offset wins. A trajectory
        that already enters legally, or stays upstream with enough remaining
        distance to brake after the horizon, is unchanged. Otherwise we seek an
        allowed crossing, then a just-stoppable plan. If even maximum braking
        cannot stop upstream and no allowed bin is attainable, return maximum
        braking and unavoidable=True. This flag includes unsafe horizon tails.

        Uses the same speed clipping and midpoint integration as entry_profile.
        Permissions apply to stop-line ENTRY, not occupancy during clearance.
        No teacher or random draw is used. Final checks run in the input dtype.
        """
        c = self.config
        result = accelerations.clone()
        b, v, _ = result.shape
        status = torch.zeros((b, v), device=result.device, dtype=torch.long)
        offsets = result.new_zeros(b, v)
        unavoidable = torch.zeros((b, v), device=result.device, dtype=torch.bool)
        vehicle_mask = batch.get("vehicle_mask", torch.ones((b, v), device=result.device, dtype=torch.bool))
        movement_mask = batch.get(
            "movement_mask", torch.ones((b, permission.shape[2]), device=result.device, dtype=torch.bool)
        )
        width = c.max_acceleration - c.min_acceleration
        margin = 1e-4  # metres; protects float32 threshold comparisons

        def stopping_distance(speed):
            distance = 0.0
            while speed > 1e-10:
                after = max(0.0, speed + c.min_acceleration * c.dt)
                distance += 0.5 * (speed + after) * c.dt
                speed = after
            return distance

        if c.min_acceleration >= 0:
            raise ValueError("vehicle feasibility projection requires negative min_acceleration")

        for bi in range(b):
            for vi in range(v):
                movement = int(batch["movement_index"][bi, vi])
                if (
                    not bool(vehicle_mask[bi, vi])
                    or movement < 0
                    or movement >= permission.shape[2]
                    or not bool(movement_mask[bi, movement])
                ):
                    continue
                distance = float(batch["distance_to_stop"][bi, vi])
                initial_speed = float(batch["initial_speed"][bi, vi])
                if distance <= 0:
                    # Already downstream: this plan cannot re-decide its entry.
                    continue
                raw = accelerations[bi, vi]
                values = raw.detach().cpu().tolist()
                allowed = (permission[bi, :, movement] >= 0.5).detach().cpu().tolist()

                def integrate(offset):
                    speed, position = initial_speed, 0.0
                    positions = []
                    for action in values:
                        action = min(c.max_acceleration, max(c.min_acceleration, action + offset))
                        after = min(c.max_speed, max(0.0, speed + action * c.dt))
                        position += 0.5 * (speed + after) * c.dt
                        positions.append(position)
                        speed = after
                    return positions, speed

                def actual_check(action):
                    # Match entry_profile's tensor arithmetic, including dtype.
                    speed = batch["initial_speed"][bi, vi].to(action)
                    position = action.new_zeros(())
                    first = None
                    for ti in range(c.horizon):
                        after = (speed + action[ti] * c.dt).clamp(0, c.max_speed)
                        position = position + 0.5 * (speed + after) * c.dt
                        if first is None and float(position) >= distance:
                            first = ti
                        speed = after
                    safe_tail = float(position) + stopping_distance(float(speed)) <= distance - margin or (
                        float(speed) <= 1e-8 and float(position) < distance
                    )
                    return first, safe_tail

                first, safe_tail = actual_check(raw)
                if (first is not None and allowed[first]) or (first is None and safe_tail):
                    continue

                candidates = []
                for ti, is_allowed in enumerate(allowed):
                    if not is_allowed:
                        continue
                    # End position >= distance+margin supplies the lower bound.
                    if integrate(width)[0][ti] < distance + margin:
                        continue
                    lo, hi = -width, width
                    if integrate(lo)[0][ti] >= distance + margin:
                        lower = lo
                    else:
                        for _ in range(40):
                            mid = (lo + hi) / 2
                            if integrate(mid)[0][ti] >= distance + margin:
                                hi = mid
                            else:
                                lo = mid
                        lower = hi
                    # Previous position <= distance-margin supplies upper bound.
                    if ti == 0:
                        upper = width
                    elif integrate(-width)[0][ti - 1] > distance - margin:
                        continue
                    elif integrate(width)[0][ti - 1] <= distance - margin:
                        upper = width
                    else:
                        lo, hi = -width, width
                        for _ in range(40):
                            mid = (lo + hi) / 2
                            if integrate(mid)[0][ti - 1] <= distance - margin:
                                lo = mid
                            else:
                                hi = mid
                        upper = lo
                    if lower > upper:
                        continue
                    offset = min(upper, max(lower, 0.0))
                    action = (raw + offset).clamp(c.min_acceleration, c.max_acceleration)
                    crossing, _ = actual_check(action)
                    if crossing != ti:
                        # Roundoff near a plateau: use the interval interior.
                        offset = (lower + upper) / 2
                        action = (raw + offset).clamp(c.min_acceleration, c.max_acceleration)
                        crossing, _ = actual_check(action)
                    if crossing == ti:
                        candidates.append((abs(offset), ti, offset, action))
                if candidates:
                    _, _, offset, action = min(candidates, key=lambda item: (item[0], item[1]))
                    result[bi, vi] = action
                    offsets[bi, vi] = offset
                    status[bi, vi] = 1
                    continue

                def can_stop(offset):
                    positions, speed = integrate(offset)
                    return positions[-1] + stopping_distance(speed) <= distance - 2 * margin

                if can_stop(-width):
                    # Largest safe offset is the closest safe member: raw was
                    # checked above and is infeasible (offset zero).
                    lo, hi = -width, 0.0
                    for _ in range(40):
                        mid = (lo + hi) / 2
                        if can_stop(mid):
                            lo = mid
                        else:
                            hi = mid
                    offset = lo
                    action = (raw + offset).clamp(c.min_acceleration, c.max_acceleration)
                    crossing, safe = actual_check(action)
                    if crossing is not None or not safe:
                        # Conservative numerical fallback in the same family.
                        offset = -width
                        action = torch.full_like(raw, c.min_acceleration)
                        crossing, safe = actual_check(action)
                    if crossing is None and safe:
                        result[bi, vi] = action
                        offsets[bi, vi] = offset
                        status[bi, vi] = 2
                        continue
                maximum_braking = torch.full_like(raw, c.min_acceleration)
                crossing, safe = actual_check(maximum_braking)
                if crossing is None and safe:
                    # An already-stationary vehicle extremely close to the line
                    # is safe even when the conservative search margin vanishes.
                    result[bi, vi] = maximum_braking
                    offsets[bi, vi] = -width
                    status[bi, vi] = 2
                    continue
                result[bi, vi] = maximum_braking
                offsets[bi, vi] = -width
                status[bi, vi] = 3
                unavoidable[bi, vi] = True
        return dict(
            accelerations=result,
            unavoidable=unavoidable,
            vehicle_projection_status=status,
            vehicle_projection_offset=offsets,
        )

    def training_loss(
        self, batch: Mapping[str, Tensor], *, rounds: int | None = None, generator=None
    ) -> dict[str, Tensor]:
        c = self.config
        pm, mm, vm = self._masks(batch)
        rounds = c.coordination_rounds if rounds is None else rounds
        if rounds < 1:
            raise ValueError("rounds must be positive")
        target_phase = batch["target_phases"].long()
        target = self.vehicle.normalize(batch["target_accelerations"])
        if target_phase.shape != (target.shape[0], c.signal_horizon):
            raise ValueError("target_phases shape must be [B,signal_horizon]")
        if target.shape[-1] != c.horizon or torch.any(target.abs() > 1.0001):
            raise ValueError("target accelerations have wrong horizon or exceed bounds")
        permission, entry = self._initial(batch, pm)
        present = self._feedback_mask(batch, vm)
        z_veh = self._vehicle_message(batch, permission, entry, mm, present)
        initial_feedback = (entry, z_veh)
        sums = {
            name: target.sum() * 0
            for name in ("phase", "vehicle", "alignment", "permission_supervision", "entry_supervision")
        }
        b = target.shape[0]
        for _ in range(rounds):
            step = torch.randint(1, c.diffusion_steps + 1, (b,), device=target.device, generator=generator)
            signal_entry, signal_peer = self._read_vehicle_feedback(initial_feedback, (entry, z_veh))
            z_sig = self._signal_context(batch, permission, signal_entry, mm, signal_peer)
            noisy_phase = self.signal.q_sample(target_phase, step, pm, generator)
            logits = self.signal(noisy_phase, step, z_sig, pm, mm, batch["phase_movements"])
            phase_loss = F.cross_entropy(logits.transpose(1, 2), target_phase)
            permission = self.permission_from_probabilities(logits.softmax(-1), batch)
            # Execution-aware teacher permissions may include clearance zeros.
            vehicle_permission = batch.get("target_permission", permission).to(permission)
            z_sig = self._vehicle_context(batch, vehicle_permission, entry, mm, z_sig)
            noise = _randn_like(target, generator)
            noisy = self.vehicle.q_sample(target, step, noise)
            prediction = self.vehicle(
                noisy, step, z_sig, batch["vehicle_features"], mm, batch["movement_index"]
            )
            reference = self.vehicle.window_reference(batch, vehicle_permission)
            clean_estimate = self.vehicle.predict_clean(noisy, step, prediction, reference)
            if c.vehicle_prediction == "clean":
                error = clean_estimate - target
            else:
                error = prediction - noise
            vehicle_loss = _masked_mean(error.square(), vm[..., None])
            clean = clean_estimate.clamp(-1, 1)
            entry = self.entry_profile(self.vehicle.denormalize(clean), batch)
            # Explicit learned reverse message, retained in the graph across K
            # rounds. No vehicles means exactly zero vehicle latent feedback.
            z_veh = self._vehicle_message(batch, permission, entry, mm, present, z_sig)
            alignment = 0.5 * (
                self.alignment_loss(entry, permission, mm)
                + self.alignment_loss(entry, vehicle_permission, mm)
            )
            permission_loss = target.sum() * 0
            if "target_permission" in batch:
                actual = batch["target_permission"].to(permission)
                # The external automaton owns all-red/yellow. A phase incidence
                # map cannot represent those zeros; do not fit impossible labels.
                active = actual.sum(-1, keepdim=True) > 0
                permission_loss = _masked_mean((permission - actual).square(), mm[:, None] & active)
            entry_loss = target.sum() * 0
            if "target_entry" in batch:
                entry_loss = _masked_mean((entry - batch["target_entry"].to(entry)).square(), mm[:, None])
            for key, value in zip(sums, (phase_loss, vehicle_loss, alignment, permission_loss, entry_loss)):
                sums[key] = sums[key] + value / rounds
        total = (
            sums["phase"]
            + sums["vehicle"]
            + c.alignment_weight * sums["alignment"]
            + c.permission_supervision_weight * sums["permission_supervision"]
            + c.entry_supervision_weight * sums["entry_supervision"]
        )
        return dict(total=total, **sums)

    @torch.no_grad()
    def sample(
        self,
        batch: Mapping[str, Tensor],
        *,
        rounds: int | None = None,
        guidance_scale: float = 0.0,
        phase_projector: Callable | None = None,
        generator=None,
        initial_accelerations: Tensor | None = None,
        project_each_step: bool | None = None,
        return_trace: bool = False,
        project_vehicle: bool = False,
    ) -> dict[str, Tensor]:
        c = self.config
        pm, mm, vm = self._masks(batch)
        rounds = c.coordination_rounds if rounds is None else rounds
        if rounds < 1 or guidance_scale < 0:
            raise ValueError("rounds must be positive and guidance_scale nonnegative")
        permission, entry = self._initial(batch, pm, initial_accelerations)
        present = self._feedback_mask(batch, vm)
        z_veh = self._vehicle_message(batch, permission, entry, mm, present)
        initial_feedback = (entry, z_veh)
        project_each_step = c.project_each_step if project_each_step is None else project_each_step
        sig_trace, veh_trace = [], []
        b, v = batch["vehicle_features"].shape[:2]
        for _ in range(rounds):
            signal_entry, signal_peer = self._read_vehicle_feedback(initial_feedback, (entry, z_veh))
            z_sig = self._signal_context(batch, permission, signal_entry, mm, signal_peer)
            phases = self.signal.sample(
                z_sig, pm, mm, batch["phase_movements"], generator, phase_projector, project_each_step
            )
            if phase_projector is not None:
                phases, permission = phase_projector(phases)
                phases = torch.as_tensor(phases, device=pm.device, dtype=torch.long)
                permission = torch.as_tensor(permission, device=z_sig.device, dtype=z_sig.dtype)
                if phases.shape != (b, c.signal_horizon) or permission.shape != entry.shape:
                    raise ValueError("phase_projector returned incorrect shapes")
                if torch.any((phases < 0) | (phases >= c.num_phases)) or not pm.gather(1, phases).all():
                    raise ValueError("phase_projector returned an invalid phase")
                if not torch.isfinite(permission).all() or torch.any((permission < 0) | (permission > 1)):
                    raise ValueError("phase_projector permissions must be finite in [0,1]")
            else:
                permission = self.permission_from_probabilities(
                    F.one_hot(phases, c.num_phases).float(), batch
                )
            z_sig = self._vehicle_context(batch, permission, entry, mm, z_sig)
            x = torch.randn((b, v, c.horizon), device=z_sig.device, dtype=z_sig.dtype, generator=generator)
            reference = self.vehicle.window_reference(batch, permission)
            for k in range(c.diffusion_steps, 0, -1):
                step = torch.full((b,), k, device=x.device, dtype=torch.long)
                prediction = self.vehicle(
                    x, step, z_sig, batch["vehicle_features"], mm, batch["movement_index"]
                )
                clean = self.vehicle.predict_clean(x, step, prediction, reference).clamp(-1, 1)
                if guidance_scale and v:
                    with torch.enable_grad():
                        candidate = clean.detach().requires_grad_(True)
                        violation = self.alignment_loss(
                            self.entry_profile(self.vehicle.denormalize(candidate), batch),
                            permission.detach(),
                            mm,
                        )
                        (gradient,) = torch.autograd.grad(violation, candidate)
                    clean = (clean - guidance_scale * gradient).clamp(-1, 1)
                ab = self.vehicle.alpha_bar[k]
                previous = self.vehicle.alpha_bar[k - 1]
                a = self.vehicle.alpha[k]
                beta = 1 - a
                mean = previous.sqrt() * beta / (1 - ab) * clean + a.sqrt() * (1 - previous) / (1 - ab) * x
                variance = beta * (1 - previous) / (1 - ab)
                x = mean + variance.sqrt() * _randn_like(x, generator) if k > 1 else clean
            accelerations = self.vehicle.denormalize(x.clamp(-1, 1)) * vm[..., None]
            raw_accelerations = accelerations.clone()
            if project_vehicle:
                repair = self.project_vehicle_actions(accelerations, permission, batch)
                accelerations = repair["accelerations"]
            else:
                repair = dict(
                    unavoidable=torch.zeros((b, v), device=accelerations.device, dtype=torch.bool),
                    vehicle_projection_status=torch.zeros(
                        (b, v), device=accelerations.device, dtype=torch.long
                    ),
                    vehicle_projection_offset=accelerations.new_zeros(b, v),
                )
            entry = self.entry_profile(accelerations, batch)
            z_veh = self._vehicle_message(batch, permission, entry, mm, present, z_sig)
            if return_trace:
                sig_trace.append(z_sig.clone())
                veh_trace.append(z_veh.clone())
        _, per_vehicle = self.entry_profile(accelerations, batch, return_per_vehicle=True)
        result = {
            "phases": phases,
            "accelerations": accelerations,
            "raw_accelerations": raw_accelerations,
            "unavoidable": repair["unavoidable"],
            "vehicle_projection_status": repair["vehicle_projection_status"],
            "vehicle_projection_offset": repair["vehicle_projection_offset"],
            "permission": permission,
            "entry": entry,
            "entry_per_vehicle": per_vehicle,
            "z_sig": z_sig,
            "z_veh": z_veh,
            "alignment": self.alignment_loss(entry, permission, mm),
        }
        if return_trace:
            result.update(z_sig_trace=torch.stack(sig_trace, 1), z_veh_trace=torch.stack(veh_trace, 1))
        return result


__all__ = [
    "ModelConfig",
    "SharedIntentEncoder",
    "CategoricalPhaseDiffusion",
    "ContinuousVehicleDiffusion",
    "CoupledDiffusionModel",
]
