"""Small synthetic mathematical checks. These are NOT A/B research results."""
import argparse
import json
from pathlib import Path

import numpy as np

from spatial_models import (MODELS, CONDITIONS, normalize, build_weights, make_stimuli,
                            score, calibrate, ridge_fit, fit_models, predict, paired_endpoint)


def check(config):
    q = np.linspace(-1, 1, 12)
    raw = np.column_stack([1.2 - q, 1.2 + q])
    # Three-column overlapping synthetic RFs, with a preserved normalized full kernel.
    kernel = np.eye(len(q)) * .6 + np.roll(np.eye(len(q)), 1, axis=1) * .2 + np.roll(np.eye(len(q)), -1, axis=1) * .2
    d = dict(column_q=q, cell_q=kernel @ q, kernel=kernel, hex1=np.arange(len(q)), hex2=np.zeros(len(q), dtype=int))
    side_data = {s: d for s in ("L", "R")}
    weights, permutations, degenerate = build_weights(raw, d["cell_q"], 0)
    np.testing.assert_allclose(kernel.sum(axis=1), 1)
    for name, w in weights.items():
        np.testing.assert_allclose(w.sum(axis=0), 1)
        if name.startswith("P"):
            assert not np.array_equal(permutations[name], np.arange(len(q)))
            np.testing.assert_array_equal(w, weights["BIO"][permutations[name]])
            np.testing.assert_allclose(w.T @ w, weights["BIO"].T @ weights["BIO"])
    assert not degenerate.any()
    stim = make_stimuli(16, 28101, side_data, config)
    for side, s in stim.items():
        np.testing.assert_array_equal(s["parameters"], stim["L"]["parameters"])
        np.testing.assert_allclose(s["x"][:, 0], s["fields"] @ kernel.T)
        assert s["masks"][:, 0].all()
        for pi, fraction in enumerate(config["missing_fractions"]):
            k = int(np.floor(fraction * len(q)))
            for ci in (1 + 2*pi, 2 + 2*pi):
                np.testing.assert_array_equal((~s["masks"][:, ci]).sum(axis=1), k)
            for mask in s["masks"][:, 2+2*pi]:
                ids = np.flatnonzero(~mask)
                assert len(ids) < 2 or np.all(np.diff(ids) == 1)
    x, y = stim["L"]["x"], stim["L"]["parameters"][:, 0]
    assert np.max(np.abs(score(x, weights=weights["BIO"]) - score(x, weights=weights["P1"]))) > .01
    fits = fit_models(x[:, 0], y, d["cell_q"], weights, config)
    predicted = predict(x, d["cell_q"], weights, fits)
    assert predicted.shape == (16, 7, 13) and np.isfinite(predicted).all()
    np.testing.assert_array_equal(predict(np.zeros_like(x), d["cell_q"], weights, fits), 0)
    for name, fit in fits.items():
        if name != "RIDGE":
            assert fit["g"] >= 0
    s = np.linspace(-.2, .2, 32)
    fit = calibrate(s, 2*s + .1)
    np.testing.assert_allclose([fit["g"], fit["b"]], [2, .1], atol=1e-5)
    fit = calibrate(np.zeros(32), np.linspace(-.5, .5, 32))
    assert fit["g"] == 0 and fit["status"] == "zero_variance"
    f = normalize(x[:, 0]); w, b = ridge_fit(f, y, .1)
    np.testing.assert_allclose(f.T @ (f @ w + b - y)/len(y) + .1*w, 0, atol=1e-12)
    np.testing.assert_allclose(np.mean(f @ w + b-y), 0, atol=1e-12)
    # Side and condition pairing tested against a directly calculated endpoint.
    preds = np.stack([predicted, predicted], axis=1)
    primary, contrasts, draws = paired_endpoint(preds, y, config)
    expected = np.abs(preds - y[:, None, None, None])[:, :, [2, 4, 6]].mean(axis=(1,2))
    np.testing.assert_allclose(primary, expected)
    np.testing.assert_allclose(contrasts[0]["mae_difference"], (primary[:, 0]-primary[:, 2]).mean())
    assert draws.shape == (2000, 16) and len(contrasts) == 4
    return dict(status="passed", evidence_scope="synthetic mathematical and interface checks only; no real coordinates, no formal stimuli or held-out performance",
                checks=["kernel and output-column normalization", "all eight paired-row permutations preserve column distributions and correlation",
                        "complete input equals unmasked field projection", "shared base parameters and exact mask counts; nonwrapping bands",
                        "same x responds to different weights", "all 13 model outputs finite; zero input gives zero",
                        "nonnegative-gain calibration and constant scores", "ridge objective and unpenalized intercept",
                        "base-stimulus paired endpoint and bootstrap dimensions"], model_names=MODELS, conditions=CONDITIONS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = check(json.loads(args.config.read_text(encoding="utf-8")))
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))
