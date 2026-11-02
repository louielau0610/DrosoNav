"""Necessary synthetic preflight: targets, causal suffix and event scoring."""
import numpy as np
from capacity_v1_tasks import scenes, perturb, port_means, reference, fit_alarm, alarm_outcome
from capacity_v1_analyze import ridge_fit, ridge_predict


def main():
    sizes = [71, 55, 94, 91]
    r, x = scenes("T2", 32, 20261022, "diagnostic_calibration")
    for j in range(0, 32, 2):
        assert r[j]["label"] == -r[j + 1]["label"]
        for condition in ("clean", "noise", "dropout"):
            a, b = [perturb(x[k], r[k], condition, sizes) for k in (j, j + 1)]
            assert np.array_equal(a[110:140], b[110:140])
        assert reference(x[j], r[j])[139] > .05
        assert reference(x[j + 1], r[j + 1])[139] < -.05
    r, _ = scenes("T1F", 64, 20261104, "holdout")
    assert all(sum(q["conflict"] == conflict and q["reliable_stream"] == source for q in r) == 16
               for conflict in (True, False) for source in ("LC4", "LPLC2"))
    assert sum(q["label"] for q in r) == 0
    r, x = scenes("T3", 40, 20261031, "threshold_calibration")
    values = [reference(xx, rr) for xx, rr in zip(x, r)]
    assert all(alarm_outcome(s, rr, -.3)["success"] for s, rr in zip(values, r))
    rng = np.random.default_rng(123)
    scores = [rng.uniform(0, 1, 280) for _ in r]
    threshold, fit = fit_alarm(scores, r)
    outcomes = [alarm_outcome(s, rr, threshold) for s, rr in zip(scores, r)]
    assert np.isclose(fit["calibration_hit"], np.mean([o["success"] for o, rr in zip(outcomes, r) if rr["label"]]))
    assert np.isclose(fit["calibration_false_alarm"], np.mean([o["alarm"] for o, rr in zip(outcomes, r) if not rr["label"]]))
    xx, yy = np.zeros((8, 3)), np.tile([-1., 1.], 4)
    assert np.array_equal(ridge_predict(ridge_fit(xx, yy), xx), np.zeros(8))
    print("Synthetic preflight passed: common suffix, reliability counterbalance, geometry, first-alarm scoring, constant diagnostic states.")


if __name__ == "__main__":
    main()
