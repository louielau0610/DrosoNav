"""Small task heads and a two-filter artificial spatial model, trained on train only."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def summary_prefix(values, complete):
    """Last, running finite mean, valid fraction, complete fraction, last validity."""
    valid = np.isfinite(values)
    count = np.cumsum(valid, axis=1)
    length = np.arange(1, values.shape[1]+1)[None, :, None]
    mean = np.divide(np.cumsum(np.where(valid, values, 0), axis=1), count,
                     out=np.full_like(values, np.nan), where=count > 0)
    return np.concatenate([values, mean, count/length, np.cumsum(complete, axis=1)/length,
                           valid.astype(float)], axis=-1)


def preprocess(x):
    median = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0. for col in x.T])
    filled = np.where(np.isfinite(x), x, median)
    mean, scale = filled.mean(axis=0), filled.std(axis=0)
    scale[scale < 1e-10] = 1
    return dict(median=median, mean=mean, scale=scale)


def transform(state, x):
    return (np.where(np.isfinite(x), x, state['median']) - state['mean']) / state['scale']


def fit_linear(x, y, seed, l2):
    state = preprocess(x)
    z = np.column_stack([transform(state, x), np.ones(len(x))])

    def objective(beta):
        logits = z @ beta
        loss = np.mean(np.logaddexp(0, logits) - y*logits) + l2/2 * (beta[:-1] @ beta[:-1])
        gradient = z.T @ (expit(logits)-y) / len(y)
        gradient[:-1] += l2*beta[:-1]
        return loss, gradient

    initial = np.random.default_rng(seed).normal(0, .01, z.shape[1])
    result = minimize(objective, initial, jac=True, method='L-BFGS-B',
                      options={'maxiter':600, 'ftol':1e-11, 'gtol':1e-7})
    if not result.success:
        raise RuntimeError(str(result.message))
    state.update(beta=result.x, iterations=result.nit, parameters=len(result.x))
    return state


def predict_linear(state, x):
    return expit(transform(state, x) @ state['beta'][:-1] + state['beta'][-1])


def fit_spatial(q, markers, y, seed, config):
    """Two shared ReLU spatial filters across 64 channels, joint logistic output."""
    n, t, d = q.shape
    k = config['learned_filters']
    state = preprocess(q.reshape(-1, d))
    z = transform(state, q)
    marker_state = preprocess(markers)
    m = transform(marker_state, markers)
    hdim = 2*k + m.shape[1]
    rng = np.random.default_rng(seed)
    initial = np.r_[rng.normal(0, .05, d*k), np.full(k,.1), rng.normal(0,.02,hdim), 0.]
    l2 = config['logistic_l2']

    def unpack(theta):
        return theta[:d*k].reshape(d,k), theta[d*k:d*k+k], theta[d*k+k:-1], theta[-1]

    def objective(theta):
        weights, bias, readout, intercept = unpack(theta)
        pre = z @ weights + bias
        h = np.maximum(pre, 0)
        x = np.concatenate([h[:,-1], h.mean(axis=1), m], axis=1)
        logits = x @ readout + intercept
        error = (expit(logits)-y) / n
        loss = np.mean(np.logaddexp(0, logits)-y*logits) + l2/2*(np.sum(weights**2)+readout@readout)
        dv = x.T @ error + l2*readout
        dh = np.broadcast_to((error[:,None,None]*readout[k:2*k]/t), h.shape).copy()
        dh[:,-1] += error[:,None]*readout[:k]
        dh *= pre > 0
        dw = np.einsum('ntd,ntk->dk', z, dh) + l2*weights
        db = dh.sum(axis=(0,1))
        return loss, np.r_[dw.ravel(), db, dv, error.sum()]

    result = minimize(objective, initial, jac=True, method='L-BFGS-B',
                      options={'maxiter':800, 'ftol':1e-10, 'gtol':1e-6})
    if not result.success:
        raise RuntimeError(str(result.message))
    weights, bias, readout, intercept = unpack(result.x)
    state.update(weights=weights, bias=bias, readout=readout, intercept=intercept,
                 marker_state=marker_state, parameters=len(result.x), iterations=result.nit)
    return state


def predict_spatial(state, q, markers):
    h = np.maximum(transform(state, q) @ state['weights'] + state['bias'], 0)
    mean = np.cumsum(h, axis=1) / np.arange(1,q.shape[1]+1)[None,:,None]
    x = np.concatenate([h, mean, transform(state['marker_state'],markers)], axis=-1)
    return expit(x @ state['readout'] + state['intercept'])
