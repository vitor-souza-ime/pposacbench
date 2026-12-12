"""Seed-level summaries, bootstrap intervals, and paired randomization tests."""

from __future__ import annotations

from itertools import product

import numpy as np


def bootstrap_mean_ci(values, *, confidence: float = 0.95, n_boot: int = 10000, seed: int = 12345):
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    if data.size == 0:
        return float("nan"), float("nan")
    if data.size == 1:
        return float(data[0]), float(data[0])
    rng = np.random.default_rng(seed)
    samples = rng.choice(data, size=(n_boot, data.size), replace=True).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(samples, [alpha, 1.0 - alpha])
    return float(low), float(high)


def exact_paired_permutation_test(differences, *, alternative: str = "two-sided") -> float:
    """Exact sign-flip test for paired seed-level differences."""
    diff = np.asarray(differences, dtype=float)
    diff = diff[np.isfinite(diff)]
    n = diff.size
    if n == 0:
        return float("nan")
    observed = float(np.mean(diff))
    signs = np.asarray(list(product([-1.0, 1.0], repeat=n)), dtype=float)
    permuted = (signs * diff[None, :]).mean(axis=1)
    tolerance = 1e-12
    if alternative == "greater":
        count = np.count_nonzero(permuted >= observed - tolerance)
    elif alternative == "less":
        count = np.count_nonzero(permuted <= observed + tolerance)
    elif alternative == "two-sided":
        count = np.count_nonzero(np.abs(permuted) >= abs(observed) - tolerance)
    else:
        raise ValueError("alternative must be two-sided, greater, or less")
    return float(count / len(permuted))


def cohens_dz(differences) -> float:
    diff = np.asarray(differences, dtype=float)
    diff = diff[np.isfinite(diff)]
    if diff.size < 2:
        return float("nan")
    sd = float(np.std(diff, ddof=1))
    return float(np.mean(diff) / sd) if sd > 0 else float("nan")


def holm_adjust(p_values) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    finite_idx = np.flatnonzero(np.isfinite(p))
    if not len(finite_idx):
        return out
    order = finite_idx[np.argsort(p[finite_idx])]
    m = len(order)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p[idx])
        running = max(running, value)
        adjusted[rank] = running
    out[order] = adjusted
    return out
