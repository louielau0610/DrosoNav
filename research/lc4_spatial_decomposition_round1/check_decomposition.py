"""Small synthetic checks and response-free real-design checks, before stage 3."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from decomposition_math import fit_predict, design, measures, bh_adjust


def check(batch):
    config = json.loads((batch / "stage2/config.json").read_text(encoding="utf-8"))
    knots = np.array([-1.0, -.1, .3, 1.0])
    y = np.array([1.0, 0.0, 2.0, -1.0])[:, None]
    evaluate = np.linspace(-1.4, 1.4, 41)
    prediction, _, fitted_knots = fit_predict(knots, y, evaluate, "M2", config)
    reference = CubicSpline(knots, y[:, 0], bc_type="natural")
    expected = reference(np.clip(evaluate, knots[0], knots[-1]))
    below, above = evaluate < knots[0], evaluate > knots[-1]
    expected[below] = y[0, 0] + reference(knots[0], 1)*(evaluate[below]-knots[0])
    expected[above] = y[-1, 0] + reference(knots[-1], 1)*(evaluate[above]-knots[-1])
    np.testing.assert_allclose(prediction[:, 0], expected, atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(fitted_knots, knots)
    q = np.linspace(-.8, .8, 12)
    for model in ["M1", "M2"]:
        prediction, _, _ = fit_predict(q, (2+3*q)[:, None], evaluate, model, config)
        np.testing.assert_allclose(prediction[:, 0], 2+3*evaluate, atol=1e-10, rtol=1e-10)
    prediction, _, _ = fit_predict(q, np.arange(12)[:, None], evaluate, "M0", config)
    np.testing.assert_allclose(prediction, 5.5)
    # A four-node path and centered residual [-2,-1,1,2] has Moran I=.4.
    adjacency = np.array([[0,1,0,0], [1,0,1,0], [0,1,0,1], [0,0,1,0]])
    r = np.array([-2., -1., 1., 2.])[:, None]
    calculated = measures(r, np.zeros_like(r), np.arange(4), adjacency)
    np.testing.assert_allclose(calculated["residual_moran_I"], [.4], atol=1e-12)
    np.testing.assert_allclose(bh_adjust([.01, .04, .03]), [.03, .04, .04])
    real_designs = []
    for side in config["sides"]:
        d = dict(np.load(batch / f"stage2/design/design_{side}.npz", allow_pickle=False))
        q = d["q"]
        for model in config["models"]:
            for fold_ids in [None, *d["random_folds"], d["spatial_folds"]]:
                for fold in ([None] if fold_ids is None else range(config["cv"]["folds"])):
                    train = np.ones(len(q), dtype=bool) if fold is None else fold_ids != fold
                    training_knots = np.quantile(q[train], config["M2"]["knot_training_quantiles"]) if model == "M2" else None
                    x = design(q[train], model, training_knots)
                    assert np.linalg.matrix_rank(x) == x.shape[1]
        real_designs.append(dict(visual_side=side, status="full rank for every fixed training design; no real responses fitted"))
    result = dict(status="PASS", evidence="Synthetic mathematics and response-free fixed-design validation only; no scientific performance results.",
                  checks=["natural spline matches independent CubicSpline with linear tails", "linear response recovery",
                          "M0 uses training mean", "known Moran I", "BH reference values", "all real training designs full rank"],
                  actual_real_weight_fits=0, real_designs=real_designs)
    (batch / "stage2/implementation_checks.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    check(args.batch)
