"""Rollout scoring conventions for the public checkpoints and controlled comparisons."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .dynamic_cfd.training import relative_l2_breakdown, weighted_relative_l2

PROTOCOLS = ("reported", "common", "selection")
PROTOCOL_HELP = (
    "reported reproduces the original per-method scores. common applies the same "
    "fluid mask and point weights to all methods. selection replays the validation "
    "target and weighting used for checkpoint selection."
)


@dataclass(frozen=True)
class RolloutScoring:
    protocol: str
    fluid_only: bool
    weight_inside_norm: bool
    merged_targets: bool

    def metadata(self) -> dict:
        return {
            **asdict(self),
            "target": "volume_state_raw + surface_state_raw"
            if self.merged_targets
            else "state_raw",
            "mask": "volume | surface"
            if self.merged_targets
            else ("valid & fluid" if self.fluid_only else "valid"),
            "weighting": (
                "norm(w * error) / norm(w * target)"
                if self.weight_inside_norm
                else "sqrt(sum(w * error^2) / sum(w * target^2))"
            ),
        }


def resolve_scoring(protocol: str, *, baseline: bool) -> RolloutScoring:
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown evaluation protocol: {protocol}")
    # The archived evaluators use different conventions for the two model families.
    # In common mode both score the same valid fluid points, with linear energy weights.
    return RolloutScoring(
        protocol=protocol,
        fluid_only=not baseline or protocol == "common",
        weight_inside_norm=protocol == "selection"
        or (baseline and protocol == "reported"),
        merged_targets=baseline and protocol == "selection",
    )


def score_frame(prediction, target, mask, weight, mean, std, scoring: RolloutScoring):
    """Return velocity, pressure and joint relative L2 for a single prediction."""
    if scoring.weight_inside_norm:
        u, p, joint, _ = relative_l2_breakdown(
            prediction[None], target[None], mask[None], weight[None], mean, std
        )
        return u.item(), p.item(), joint.item()

    prediction = prediction * std + mean
    target = target * std + mean

    def error(channels: slice) -> float:
        return weighted_relative_l2(
            prediction[None, :, channels],
            target[None, :, channels],
            mask[None],
            weight[None],
        ).item()

    return error(slice(0, 3)), error(slice(3, 4)), error(slice(0, 4))
