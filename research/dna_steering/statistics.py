"""Paired seed/context uncertainty used by the current Go2 comparison."""
import numpy as np


def interval(delta, confidence=0.95, draws=6000):
    rng = np.random.default_rng(346901)
    s, b = delta.shape
    si, bi = (rng.integers(s, size=(draws, s)), rng.integers(b, size=(draws, b)))
    sampled = delta[si[:, :, None], bi[:, None, :]].mean((1, 2))
    return np.quantile(sampled, [(1 - confidence) / 2, (1 + confidence) / 2]).tolist()
