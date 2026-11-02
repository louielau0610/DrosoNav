"""Fixed B stimulus, readouts, calibration and paired endpoint; no data access."""
import numpy as np
from scipy.optimize import minimize

MODELS = ["BIO", "SMOOTH", "MOMENT", "RIDGE", "UNIFORM"] + [f"P{i}" for i in range(1, 9)]
CONDITIONS = ["complete", "scatter_10", "band_10", "scatter_25", "band_25", "scatter_50", "band_50"]


def normalize(x, axis=-1):
    total = np.sum(x, axis=axis, keepdims=True)
    return np.divide(x, total, out=np.zeros_like(x, dtype=float), where=total != 0)


def build_weights(raw, q, side_index):
    bio = normalize(raw, axis=0)
    design = np.column_stack([np.ones(len(q)), q])
    smooth_raw = np.maximum(design @ np.linalg.lstsq(design, bio, rcond=None)[0], 0)
    result = {"BIO": bio, "SMOOTH": normalize(smooth_raw, axis=0),
              "UNIFORM": np.full_like(bio, 1 / len(q))}
    permutations = {}
    for i in range(1, 9):
        # Same specified seed with a fixed side substream; both actual maps are saved.
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([28400 + i, side_index])))
        perm = rng.permutation(len(q))
        result[f"P{i}"] = bio[perm]
        permutations[f"P{i}"] = perm
    return result, permutations, np.sum(smooth_raw, axis=0) == 0


def make_stimuli(n, seed, side_data, config):
    rng = np.random.Generator(np.random.PCG64(seed))
    pars = np.column_stack([rng.uniform(*config["q0_range"], n),
                            rng.uniform(*config["sigma_range"], n),
                            rng.uniform(*config["amplitude_range"], n)])
    result = {}
    for side_index, side in enumerate(("L", "R")):
        d = side_data[side]
        q = d["column_q"]
        # Independent named streams prevent noise/mask draw order from changing labels.
        noise_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, side_index, 1])))
        mask_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, side_index, 2])))
        noise = noise_rng.normal(0, config["noise_sd"], (n, len(q)))
        fields = np.clip(pars[:, 2, None] * np.exp(-((q[None] - pars[:, 0, None]) ** 2) / (2 * pars[:, 1, None] ** 2)) + noise, 0, 1)
        masks = np.ones((n, len(CONDITIONS), len(q)), dtype=bool)
        order = np.lexsort((d["hex2"], d["hex1"], q))
        for row in range(n):
            for p_index, fraction in enumerate(config["missing_fractions"]):
                k = int(np.floor(fraction * len(q)))
                masks[row, 1 + 2 * p_index, mask_rng.choice(len(q), k, replace=False)] = False
                start = mask_rng.integers(0, len(q) - k + 1)
                masks[row, 2 + 2 * p_index, order[start:start + k]] = False
        x = (fields[:, None, :] * masks) @ d["kernel"].T
        result[side] = dict(parameters=pars, noise=noise, fields=fields, masks=masks, x=x)
    return result


def score(x, weights=None, q=None):
    if q is not None:
        numerator, denominator = x @ q, x.sum(axis=-1)
    else:
        r = x @ weights
        numerator, denominator = r[..., 1] - r[..., 0], r.sum(axis=-1)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)


def calibrate(s, target):
    if np.ptp(s) == 0:
        return dict(g=0.0, b=float(target.mean()), mse=float(np.mean((target - target.mean()) ** 2)), status="zero_variance")
    # Standardize internally for conditioning; this cannot reverse the score direction.
    center, scale = float(s.mean()), float(s.std())
    z = (s - center) / scale
    slope = max(0.0, float(np.mean(z * (target - target.mean()))))
    def objective(theta):
        residual = np.clip(theta[0] * z + theta[1], -1, 1) - target
        return np.mean(residual ** 2)
    fit = minimize(objective, [slope, float(target.mean())], method="Powell",
                   bounds=[(0, None), (None, None)], options={"xtol": 1e-10, "ftol": 1e-12})
    constant_mse = objective([0, target.mean()])
    a, b = fit.x if fit.fun < constant_mse else (0.0, float(target.mean()))
    return dict(g=float(a / scale), b=float(b - a * center / scale),
                mse=float(min(fit.fun, constant_mse)), status=str(fit.message))


def ridge_fit(features, target, penalty):
    mean_x, mean_y = features.mean(axis=0), target.mean()
    centered = features - mean_x
    weights = np.linalg.solve(centered.T @ centered / len(target) + penalty * np.eye(features.shape[1]),
                              centered.T @ (target - mean_y) / len(target))
    return weights, float(mean_y - mean_x @ weights)


def calibrate_ridge(x, target, penalties):
    features = normalize(x)
    fold_ids = np.arange(len(target)) % 4
    records = []
    for penalty in penalties:
        cv_pred = np.empty(len(target))
        for fold in range(4):
            train = fold_ids != fold
            w, b = ridge_fit(features[train], target[train], penalty)
            cv_pred[~train] = np.clip(features[~train] @ w + b, -1, 1)
        records.append(dict(penalty=penalty, mse=float(np.mean((cv_pred - target) ** 2)), fold_predictions=cv_pred.tolist()))
    chosen = min(records, key=lambda r: (r["mse"], -r["penalty"]))["penalty"]
    w, b = ridge_fit(features, target, chosen)
    return dict(weights=w.tolist(), b=b, penalty=chosen, cv=records)


def fit_models(x, target, q, weights, config):
    fits = {}
    for name in MODELS:
        if name == "RIDGE":
            fits[name] = calibrate_ridge(x, target, config["ridge_penalties"])
        else:
            s = score(x, q=q) if name == "MOMENT" else score(x, weights=weights[name])
            fits[name] = calibrate(s, target)
    return fits


def predict(x, q, weights, fits):
    result = np.empty(x.shape[:-1] + (len(MODELS),))
    for index, name in enumerate(MODELS):
        fit = fits[name]
        if name == "RIDGE":
            prediction = normalize(x) @ np.array(fit["weights"]) + fit["b"]
        else:
            s = score(x, q=q) if name == "MOMENT" else score(x, weights=weights[name])
            prediction = fit["g"] * s + fit["b"]
        result[..., index] = np.where(x.sum(axis=-1) == 0, 0, np.clip(prediction, -1, 1))
    return result


def paired_endpoint(predictions, target, config):
    # predictions: base, side, condition, model; sides/conditions stay inside a base ID.
    errors = np.abs(predictions - target[:, None, None, None])
    primary = errors[:, :, [2, 4, 6], :].mean(axis=(1, 2))
    comparisons = {name: primary[:, 0] - primary[:, MODELS.index(name)] for name in ("MOMENT", "RIDGE", "SMOOTH")}
    comparisons["P_mean"] = primary[:, 0] - primary[:, 5:].mean(axis=1)
    rng = np.random.Generator(np.random.PCG64(config["bootstrap_seed"]))
    draws = rng.integers(len(target), size=(config["bootstrap_samples"], len(target)))
    summaries = []
    for name, difference in comparisons.items():
        lo, hi = np.quantile(difference[draws].mean(axis=1), [0.025, 0.975])
        summaries.append(dict(comparison="BIO-" + name, mae_difference=float(difference.mean()), ci_low=float(lo), ci_high=float(hi)))
    return primary, summaries, draws
