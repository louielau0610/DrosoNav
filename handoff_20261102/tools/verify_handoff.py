"""Read-only package verification for the 2026-11-02 dna_steering handoff.

Loads every frozen selected model and checks that the batch is complete.
No simulation, no training, no file writes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULT = ROOT / "research/dna_steering/results/coordination_replication_20261102_01"
METHODS = ["roles", "generic", "roles_ff", "functional_ff", "generic_ff",
           "no_local", "ca", "central", "functional_state", "generic_state"]
SEEDS = [501, 502, 503, 504, 505]


def main() -> int:
    from research.dna_steering.replication_core import SeedPolicy

    completion = json.loads((RESULT / "completion.json").read_text(encoding="utf-8"))
    assert completion["stage"] == "complete", completion
    assert completion["test_opened"] is True
    assert completion["trained_fits"] == 50

    loaded = 0
    for kind in METHODS:
        for seed in SEEDS:
            weight = RESULT / "models" / kind / str(seed) / "selected.pt"
            assert weight.exists(), weight
            model = SeedPolicy(kind, [seed])
            model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
            model.reset(1)
            with torch.no_grad():
                out = model((torch.zeros(1, 7), torch.zeros(1, 6, 5)))
            assert tuple(out.shape) == (1, 6), (kind, seed, out.shape)
            assert torch.isfinite(out).all(), (kind, seed)
            loaded += 1

    metrics = RESULT / "confirmation" / "metrics.csv"
    assert metrics.exists() and metrics.stat().st_size > 0
    for name in ["result.md", "interpretation.md", "summary.csv", "primary_summary.csv",
                 "comparisons.csv", "by_seed.csv", "by_speed.csv"]:
        assert (RESULT / "confirmation" / name).exists(), name

    print(f"OK: loaded {loaded} selected models ({len(METHODS)} methods x {len(SEEDS)} seeds)")
    print(f"OK: completion={completion['stage']}, test_opened={completion['test_opened']}, "
          f"main_episodes={completion['main']['episodes']}")
    print(f"OK: confirmation metrics bytes={metrics.stat().st_size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
