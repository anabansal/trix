"""Risk-controlled flagging threshold (report Sec. 5.7, Sec. 10.1).

A claim is *accepted* when its fused score is below lambda and *flagged /
abstained* otherwise. Two calibrations are provided:

* ``joint`` - Conformal Risk Control (Angelopoulos et al.) with the monotone
  loss L_i(lambda) = 1[hallucinated_i and score_i < lambda]. Picks the largest
  lambda with (n * R_hat(lambda) + B) / (n + 1) <= alpha, which bounds
  E[P(accepted and hallucinated)] <= alpha under exchangeability.
* ``selective`` - bounds the hallucination rate *among accepted* answers,
  with probability >= 1 - delta, via Learn-then-Test fixed-sequence testing
  with exact binomial tail p-values (strict -> lax thresholds).

Both assume calibration and deployment data are exchangeable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ConformalResult:
    threshold: float
    target: float
    mode: str
    achieved_risk: float = float("nan")  # hallucination rate among accepted (test)
    abstention: float = float("nan")
    coverage: float = float("nan")
    joint_risk: float = float("nan")


def _candidates(scores: np.ndarray) -> np.ndarray:
    u = np.unique(scores)
    return np.concatenate([[-np.inf], (u[:-1] + u[1:]) / 2 if len(u) > 1 else [], [np.inf]])


def crc_threshold(scores: np.ndarray, labels: np.ndarray, alpha: float, B: float = 1.0) -> float:
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    n = len(scores)
    best = -np.inf
    for lam in _candidates(scores):
        risk = float(np.mean((labels == 1) & (scores < lam)))
        if (n * risk + B) / (n + 1) <= alpha:
            best = lam
        else:
            break  # loss is monotone in lambda
    return float(best)


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(Bin(n, p) <= k), computed in log space."""
    if n == 0:
        return 1.0
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    logs = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p)
        for i in range(0, k + 1)
    ]
    m = max(logs)
    return min(1.0, math.exp(m) * sum(math.exp(v - m) for v in logs))


def ltt_selective_threshold(scores: np.ndarray, labels: np.ndarray, alpha: float, delta: float = 0.1,
                            min_accept: int = 1) -> float:
    """Largest lambda whose selective risk is certified <= alpha (fixed-sequence LTT)."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    best = -np.inf
    for lam in _candidates(scores)[1:]:  # strict -> lax
        acc = scores < lam
        n_acc = int(acc.sum())
        if n_acc < min_accept:
            continue
        k = int((labels[acc] == 1).sum())
        p_value = _binom_cdf(k, n_acc, alpha)  # H0: selective risk > alpha
        if p_value <= delta:
            best = lam
        else:
            break
    return float(best)


def evaluate_threshold(scores: np.ndarray, labels: np.ndarray, lam: float) -> dict:
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    acc = scores < lam
    n_acc = int(acc.sum())
    return {
        "achieved_risk": float((labels[acc] == 1).mean()) if n_acc else 0.0,
        "abstention": float(1.0 - acc.mean()),
        "coverage": float(acc.mean()),
        "joint_risk": float(((labels == 1) & acc).mean()),
    }


def calibrate(scores_cal, labels_cal, alpha: float, mode: str = "selective", delta: float = 0.1) -> float:
    if mode == "joint":
        return crc_threshold(scores_cal, labels_cal, alpha)
    if mode == "selective":
        return ltt_selective_threshold(scores_cal, labels_cal, alpha, delta)
    raise ValueError(mode)


def risk_table(scores_cal, labels_cal, scores_test, labels_test, alphas, mode="selective", delta=0.1) -> list[ConformalResult]:
    rows = []
    for a in alphas:
        lam = calibrate(scores_cal, labels_cal, a, mode, delta)
        ev = evaluate_threshold(scores_test, labels_test, lam)
        rows.append(ConformalResult(threshold=lam, target=a, mode=mode, **ev))
    return rows
