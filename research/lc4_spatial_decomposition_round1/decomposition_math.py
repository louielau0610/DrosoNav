"""Fixed low-dimensional regression and residual statistics; no data/IO or RNG."""
import numpy as np
from scipy.stats import rankdata


def design(q, model, knots=None):
    q = np.asarray(q, dtype=float)
    if model == "M0":
        return np.ones((len(q), 1))
    if model == "M1":
        return np.column_stack([np.ones(len(q)), q])
    if model != "M2" or knots is None or len(knots) != 4 or not np.all(np.diff(knots) > 0):
        raise ValueError("Fixed M2 requires four distinct ordered training knots.")
    positive_cubes = np.maximum(q[:, None] - knots[None, :], 0) ** 3
    divided = (positive_cubes[:, :3] - positive_cubes[:, 3, None]) / (knots[3] - knots[:3])[None, :]
    return np.column_stack([np.ones(len(q)), q, divided[:, 0]-divided[:, 2], divided[:, 1]-divided[:, 2]])


def fit_predict(q_train, y_train, q_eval, model, config):
    # Boundaries/internal knots depend exclusively on this training fold's q.
    knots = np.quantile(q_train, config["M2"]["knot_training_quantiles"]) if model == "M2" else None
    train = design(q_train, model, knots)
    evaluate = design(q_eval, model, knots)
    coefficients, _, rank, _ = np.linalg.lstsq(train, y_train, rcond=None)
    if rank != train.shape[1]:
        raise ValueError(f"Rank-deficient frozen {model}; stop instead of changing complexity.")
    return evaluate @ coefficients, coefficients, knots


def errors(y, prediction):
    residual = y - prediction
    centered_y = y - y.mean(axis=0, keepdims=True)
    tss = np.sum(centered_y ** 2, axis=0)
    sse = np.sum(residual ** 2, axis=0)
    rho = np.divide(sse, tss, out=np.full_like(sse, np.nan), where=tss > 0)
    return dict(r2=1-rho, mae=np.mean(np.abs(residual), axis=0), rmse=np.sqrt(sse/len(y)),
                residual_energy_ratio=rho, trend_explained_fraction=1-rho)


def measures(y, prediction, q, adjacency):
    """Columns are separate response vectors, including all fixed permutations."""
    residual = y - prediction
    result = errors(y, prediction)
    centered_r = residual - residual.mean(axis=0, keepdims=True)
    energy = np.sum(centered_r ** 2, axis=0)
    numerator = np.sum(centered_r * (adjacency @ centered_r), axis=0)
    moran = np.divide(len(y) / adjacency.sum() * numerator, energy, out=np.full_like(energy, np.nan), where=energy > 0)
    ranks = rankdata(residual, axis=0)
    ranks -= ranks.mean(axis=0, keepdims=True)
    q_ranks = rankdata(q); q_ranks -= q_ranks.mean()
    denominator = np.sqrt(np.sum(ranks ** 2, axis=0) * np.sum(q_ranks ** 2))
    spearman = np.divide(q_ranks @ ranks, denominator, out=np.full_like(denominator, np.nan), where=denominator > 0)
    result.update(residual_moran_I=moran, residual_q_spearman=spearman,
                  negative_prediction_fraction=np.mean(prediction < 0, axis=0))
    return result


def bh_adjust(p_values):
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    adjusted = np.minimum.accumulate((ordered * len(values) / np.arange(1, len(values)+1))[::-1])[::-1]
    result = np.empty_like(values); result[order] = np.minimum(adjusted, 1)
    return result


def upper_tail(observed, null):
    null = np.asarray(null, dtype=float)
    if not np.isfinite(observed) or not np.isfinite(null).all():
        return np.nan
    return float((1 + np.sum(null >= observed)) / (len(null) + 1))
