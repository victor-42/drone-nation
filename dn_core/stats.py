"""Small statistics helpers for evaluation (95% CIs on fixed seed sets, PLAN §6)."""
from __future__ import annotations

import numpy as np


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """(mean, lo, hi) bootstrap percentile CI of the mean; None entries / non-finite values are dropped."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_difference_ci(a, b, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """CI of mean(a - b) over paired episodes (same seeds) -- the right test for "planner X beats Y"."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return bootstrap_ci(a - b, n_boot, alpha, seed)
