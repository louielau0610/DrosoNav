"""v38 continuous source-aware yielding, wall-commitment recovery and structured ablations.

Consolidates the causal findings from mechanism studies 01-11 into a single
continuous, end-to-end differentiable neural circuit with zero external cue gates,
zero fixed-duration pulses and zero monkey-patching, while preserving full
compatibility with the v37 checkpoint for controlled before/after and ablation
comparisons.
"""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from channel_competition.bio_navigation import BioNavigator, BioParameters, DEFAULT_CHECKPOINT
from channel_competition.fly_navigation import positive_parameter
from channel_competition.object_motion import smooth_fraction
from channel_competition.passage_recovery import FlyPassageRecoveryNetwork


@dataclass
class CircuitV38Config:
    """Switchable mechanisms for v38 upgrades and paper ablation studies."""

    fix_yield_write: bool = True
    fix_upstream_withdrawal: bool = True
    fix_wall_commitment: bool = True
    late_yield_gain: float = 0.60
    upstream_withdrawal_strength: float = 1.0
    local_goal_gain: float = 2.8
    local_hazard_gain: float = 11.0
    local_choice_gain: float = 6.0
    # Ablation switches (False in nominal v38)
    ablate_no_yield_memory: bool = False
    ablate_global_clamp: bool = False
    ablate_fixed_release_gate: float | None = None
    ablate_unit_population: bool = False


class FlySourceYieldNetwork(FlyPassageRecoveryNetwork):
    """v38 bio-inspired circuit with continuous source-aware upstream withdrawal.

    Fixes three failure modes established on frozen v37 without adding any planner,
    action veto, external cue gate or high-capacity MLP:
    1. Non-vetoing crossing yield evidence: negative stopping room no longer
       suppresses yielding when positive clearance lateness indicates conflict.
    2. Source-aware upstream forward withdrawal: an actively yielding transverse
       track attenuates inherited positive forward drive continuously, while
       rear-approaching tracks (normal_x ~ 0) retain full forward escape drive.
    3. Balanced directional competition: restores local choice gain relative to
       hazard inhibition so symmetric competing walls break deadlock cleanly.
    """

    architecture = "fly_circuit_v38"

    def __init__(self, parameters=None, config: CircuitV38Config | None = None):
        super().__init__(parameters)
        self.config = config or CircuitV38Config()
        self.raw_late_yield_gain = positive_parameter(self.config.late_yield_gain)
        self.raw_upstream_withdrawal = nn.Parameter(
            torch.tensor(self._logit(self.config.upstream_withdrawal_strength))
        )
        self._cached_upstream_withdrawal = None

    @staticmethod
    def _logit(p: float) -> float:
        p = min(max(p, 1e-4), 1.0 - 1e-4)
        return math.log(p / (1.0 - p))

    @classmethod
    def from_v37_checkpoint(
        cls,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        config: CircuitV38Config | None = None,
    ):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        cfg = config or CircuitV38Config()
        model = cls(BioParameters(**payload["parameters"]), config=cfg)
        missing, unexpected = model.load_state_dict(payload["model"], strict=False)
        allowed_missing = {"raw_late_yield_gain", "raw_upstream_withdrawal"}
        if set(missing) - allowed_missing or unexpected:
            raise ValueError(f"Unexpected state_dict mismatch: missing={missing}, unexpected={unexpected}")
        with torch.no_grad():
            if cfg.fix_wall_commitment:
                for param, target_gain in (
                    (model.raw_local_goal, cfg.local_goal_gain),
                    (model.raw_local_hazard, cfg.local_hazard_gain),
                    (model.raw_local_choice, cfg.local_choice_gain),
                ):
                    param.fill_(math.log(math.expm1(target_gain)))
            if cfg.ablate_no_yield_memory:
                model.retain_yield.zero_()
            if cfg.ablate_fixed_release_gate is not None:
                # Force sigmoid(release) == ablate_fixed_release_gate
                model.release.weight.zero_()
                model.release.bias.fill_(cls._logit(cfg.ablate_fixed_release_gate))
        return model.eval()

    def choice_logits(self, margins):
        if not self.config.fix_yield_write:
            return super().choice_logits(margins)
        width = F.softplus(self.anticipation.raw_width)[0]
        # Negative stopping room means the body is already inside its stopping distance;
        # it must not veto yielding when clearance lateness (margins[..., 1]) is positive.
        stop_norm = (margins[..., 0] / width).clamp(0.0, 4.0)
        late_norm = (margins[..., 1] / width).clamp(-4.0, 4.0)
        late_gain = torch.maximum(
            self.choice_weight[1].clamp_min(0.0),
            F.softplus(self.raw_late_yield_gain),
        )
        return self.choice_weight[0].clamp_min(0.0) * stop_norm + late_gain * late_norm + self.choice_bias

    def local_goal_readout(self, population, ego, distance):
        if not self.config.ablate_unit_population:
            return super().local_goal_readout(population, ego, distance)
        direction = F.normalize(population @ self.directions, dim=-1, eps=1e-6)
        goal, advance, pfl2, _ = self.goal(ego, direction=direction)
        return goal, advance, pfl2, direction[:, 0] * self.goal.confidence(ego)

    def forward_withdrawal(self, fields, native, suppress_travel, suppress_turn):
        effective = super().forward_withdrawal(fields, native, suppress_travel, suppress_turn)
        across, along, span_n, span_u, speed, axis_x, normal_x, _, _, moving = fields.unbind(-1)
        width_m = F.softplus(self.anticipation.raw_width)[0]
        if self.config.ablate_global_clamp:
            # Non-source-aware ablation: suppress forward drive whenever any moving track
            # is close within the encounter horizon, regardless of transverse normal_x.
            near_any = smooth_fraction(width_m * 3.0 - (across - span_n), 0.0, width_m)
            active = moving * near_any * smooth_fraction(along + span_u + width_m, 0.0, width_m)
            self._cached_upstream_withdrawal = active.amax(-1).clamp(0.0, 1.0)
        elif self.config.fix_upstream_withdrawal:
            # Source-aware continuous attenuation: only tracks whose travel line lies
            # ahead of the robot center (across > 0) and crosses transversely (normal_x)
            # attenuate inherited positive forward drive. Rear pursuers (across <= 0,
            # normal_x ~ 0) and head-on/already-entered paths retain full escape drive.
            ahead_line = smooth_fraction(across, 0.0, width_m)
            transverse = smooth_fraction(normal_x, 0.25, 0.55)
            self._cached_upstream_withdrawal = (effective * ahead_line * transverse * moving).amax(-1).clamp(
                0.0, 1.0
            )
        else:
            self._cached_upstream_withdrawal = None
        return effective

    def passage_travel(self, native, activity):
        base = super().passage_travel(native, activity)
        if self._cached_upstream_withdrawal is not None:
            gain = (
                1.0
                if self.config.ablate_global_clamp
                else torch.sigmoid(self.raw_upstream_withdrawal)
            )
            base = base - gain * self._cached_upstream_withdrawal * native.relu()
        return base

    def budget(self):
        result = super().budget()
        result["architecture"] = self.architecture
        result["v38_config"] = asdict(self.config)
        result["learning"] = (
            "Continuous non-vetoing yield evidence, source-aware upstream forward withdrawal, "
            "and balanced local directional competition; zero external cue gates."
        )
        return result


class V38Navigator(BioNavigator):
    """BioNavigator drop-in adapter for v38 and structured ablations."""

    def __init__(
        self,
        course,
        checkpoint=DEFAULT_CHECKPOINT,
        intent_seed=0,
        config: CircuitV38Config | None = None,
    ):
        torch.set_num_threads(1)
        model = FlySourceYieldNetwork.from_v37_checkpoint(checkpoint, config=config)
        training = {"initialized_from": str(checkpoint), "v38_config": asdict(model.config)}
        self.setup(course, model, checkpoint, training, intent_seed)
