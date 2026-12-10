"""Evaluation statistics for search planners (paired over the same episodes; PLAN §6, ADR 0012 §5)."""
from __future__ import annotations

import numpy as np


def censored(values, budget: float) -> np.ndarray:
    return np.array([budget if v is None else float(v) for v in values], dtype=float)


def paired_median_reduction(base, new, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0):
    """Relative reduction of the median, 1 - median(new) / median(base), with a paired bootstrap CI
    (episodes resampled jointly). Returns (point, lo, hi)."""
    base = np.asarray(base, dtype=float)
    new = np.asarray(new, dtype=float)
    assert base.shape == new.shape and len(base) > 0
    point = 1.0 - np.median(new) / max(np.median(base), 1e-9)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(base), size=(n_boot, len(base)))
    mb = np.median(base[idx], axis=1)
    mn = np.median(new[idx], axis=1)
    red = 1.0 - mn / np.maximum(mb, 1e-9)
    return float(point), float(np.quantile(red, alpha / 2)), float(np.quantile(red, 1 - alpha / 2))


def paired_median_difference(a, b, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0):
    """median(a) - median(b) with a paired bootstrap CI."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = np.median(a[idx], axis=1) - np.median(b[idx], axis=1)
    return float(np.median(a) - np.median(b)), float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))


def search_gate(rows_learned: list[dict], rows_classical: list[dict], budget: float,
                min_reduction: float = 0.20) -> dict:
    """Phase-5 gate (ADR 0012): learned >= 20 % lower median time-to-all than classical, paired CI excluding 0,
    and no more false confirms (paired mean difference <= 0)."""
    from dn_core.stats import paired_difference_ci
    by_seed_c = {r["seed"]: r for r in rows_classical}
    pairs = [(r, by_seed_c[r["seed"]]) for r in rows_learned if r["seed"] in by_seed_c]
    tl = censored([p[0]["time_to_all"] for p in pairs], budget)
    tc = censored([p[1]["time_to_all"] for p in pairs], budget)
    red = paired_median_reduction(tc, tl)
    fc = paired_difference_ci([p[0]["false_confirms"] for p in pairs], [p[1]["false_confirms"] for p in pairs])
    passed_time = red[0] >= min_reduction and red[1] > 0
    passed_false = fc[0] is not None and fc[0] <= 0.0
    return {"episodes": len(pairs), "median_time_to_all_learned": float(np.median(tl)),
            "median_time_to_all_classical": float(np.median(tc)),
            "median_reduction": red, "false_confirm_diff": fc,
            "passed_time": bool(passed_time), "passed_false_confirms": bool(passed_false),
            "passed": bool(passed_time and passed_false), "min_reduction": min_reduction}
