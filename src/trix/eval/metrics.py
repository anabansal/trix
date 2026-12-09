"""Detection metrics. Convention: label 1 = hallucination, higher score = more
likely hallucinated."""

from __future__ import annotations

import numpy as np


def _clean(y, s):
    y, s = np.asarray(y, dtype=int), np.asarray(s, dtype=float)
    ok = ~np.isnan(s)
    return y[ok], s[ok]


def rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based) with ties."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def auroc(y, s) -> float:
    y, s = _clean(y, s)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y, s) -> float:
    """Average precision."""
    y, s = _clean(y, s)
    if (y == 1).sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float(np.sum(precision * y) / y.sum())


def fpr_at_tpr(y, s, tpr: float = 0.95) -> float:
    y, s = _clean(y, s)
    pos = np.sort(s[y == 1])
    if pos.size == 0 or (y == 0).sum() == 0:
        return float("nan")
    k = int(np.floor((1 - tpr) * len(pos)))
    thr = pos[min(k, len(pos) - 1)]
    return float((s[y == 0] >= thr).mean())


def threshold_at_tpr(y, s, tpr: float = 0.95) -> float:
    y, s = _clean(y, s)
    pos = np.sort(s[y == 1])
    k = int(np.floor((1 - tpr) * len(pos)))
    return float(pos[min(k, len(pos) - 1)])


def f1_at(y, s, thr: float) -> float:
    y, s = _clean(y, s)
    pred = s >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def best_f1_threshold(y, s) -> float:
    y, s = _clean(y, s)
    cands = np.unique(s)
    scores = [f1_at(y, s, t) for t in cands]
    return float(cands[int(np.argmax(scores))]) if len(cands) else 0.5


def false_alarm_rate(y, s, thr: float) -> float:
    """Fraction of correct answers (label 0) flagged at threshold thr."""
    y, s = _clean(y, s)
    neg = y == 0
    return float((s[neg] >= thr).mean()) if neg.any() else float("nan")


def ece(probs, outcomes, n_bins: int = 10) -> float:
    p, o = np.asarray(probs, float), np.asarray(outcomes, float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - o[m].mean())
    return float(total)


def span_prf(pred_spans: list[tuple[int, int]], gold_spans: list[tuple[int, int]]) -> tuple[float, float, float]:
    """Character-overlap precision / recall / F1 (RAGTruth span-level)."""

    def chars(spans):
        out = set()
        for s, e in spans:
            out.update(range(s, e))
        return out

    p, g = chars(pred_spans), chars(gold_spans)
    if not p and not g:
        return 1.0, 1.0, 1.0
    tp = len(p & g)
    prec = tp / len(p) if p else 0.0
    rec = tp / len(g) if g else 0.0
    f1 = 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)
    return prec, rec, f1


def summary(y, s, thr: float | None = None) -> dict:
    """AUROC, AUPRC, FPR@95%TPR and F1 / false-alarm at a threshold
    (default: the best-F1 threshold, which should be chosen on a dev split)."""
    if thr is None:
        thr = best_f1_threshold(y, s)
    return {
        "auroc": auroc(y, s),
        "auprc": auprc(y, s),
        "fpr95": fpr_at_tpr(y, s, 0.95),
        "f1": f1_at(y, s, thr),
        "false_alarm": false_alarm_rate(y, s, thr),
        "threshold": thr,
        "n": int(len(_clean(y, s)[0])),
    }
