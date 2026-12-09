"""Uncertainty and significance: paired bootstrap over items (1,000
resamples) and DeLong's test for correlated AUROCs."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from trix.eval.metrics import auroc


def bootstrap_ci(metric: Callable, y, s, n_resamples: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """Point estimate and percentile CI for metric(y, s)."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    rng = np.random.default_rng(seed)
    point = metric(y, s)
    vals = []
    n = len(y)
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        v = metric(y[idx], s[idx])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return point, float("nan"), float("nan")
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(point), float(lo), float(hi)


def paired_bootstrap_pvalue(metric: Callable, y, s_a, s_b, n_resamples: int = 1000, seed: int = 0) -> float:
    """Two-sided p-value for metric(a) - metric(b) = 0, resampling items jointly."""
    y = np.asarray(y)
    s_a, s_b = np.asarray(s_a, float), np.asarray(s_b, float)
    rng = np.random.default_rng(seed)
    obs = metric(y, s_a) - metric(y, s_b)
    diffs = []
    n = len(y)
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        d = metric(y[idx], s_a[idx]) - metric(y[idx], s_b[idx])
        if np.isfinite(d):
            diffs.append(d)
    diffs = np.asarray(diffs)
    if diffs.size == 0:
        return float("nan")
    # Shift to the null and count as-or-more-extreme differences.
    centred = diffs - diffs.mean()
    p = (np.sum(np.abs(centred) >= abs(obs)) + 1) / (len(centred) + 1)
    return float(min(1.0, p))


# --------------------------------------------------------------------------- #
# DeLong (fast algorithm of Sun & Xu, 2014)
# --------------------------------------------------------------------------- #
def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def _structural(preds: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """preds: (k, n) with the m positives first."""
    k, n_total = preds.shape
    n = n_total - m
    pos, neg = preds[:, :m], preds[:, m:]
    tx = np.array([_midrank(p) for p in pos])
    ty = np.array([_midrank(q) for q in neg])
    tz = np.array([_midrank(r) for r in preds])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    return aucs, sx / m + sy / n


def delong_test(y, s_a, s_b) -> tuple[float, float, float]:
    """Return (auc_a, auc_b, two-sided p-value) for correlated ROC curves."""
    y = np.asarray(y, dtype=int)
    s_a, s_b = np.asarray(s_a, float), np.asarray(s_b, float)
    ok = ~(np.isnan(s_a) | np.isnan(s_b))
    y, s_a, s_b = y[ok], s_a[ok], s_b[ok]
    order = np.argsort(-y, kind="mergesort")  # positives first
    m = int((y == 1).sum())
    if m == 0 or m == len(y):
        return float("nan"), float("nan"), float("nan")
    preds = np.vstack([s_a[order], s_b[order]])
    aucs, cov = _structural(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return float(aucs[0]), float(aucs[1]), 1.0
    z = (aucs[0] - aucs[1]) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return float(aucs[0]), float(aucs[1]), float(p)


def auroc_ci(y, s, n_resamples: int = 1000, seed: int = 0):
    return bootstrap_ci(auroc, y, s, n_resamples, seed)
