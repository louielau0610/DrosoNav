"""DrosoNav recurrent navigation policy."""

from pathlib import Path

from .policy import DrosoNav, load_core

PUBLISHED_SEEDS = (101, 202, 303, 404, 505)
CHECKPOINTS = Path(__file__).with_name("checkpoints")


def load_policy(seed=101):
    """Load a frozen, published DrosoNav policy on the CPU."""
    if seed not in PUBLISHED_SEEDS:
        raise ValueError(f"Choose one of the published seeds {PUBLISHED_SEEDS}")
    model, _ = load_core(CHECKPOINTS / f"flynav_core_v2_s{seed}.pt")
    return model
