"""Fusion by stacking (report Sec. 5.7) and per-flag reasons (Table 17).

A small L2-regularised logistic regression (Newton / IRLS, numpy only) is
trained on a small labelled split over the label-free instrument outputs.
Missing features (e.g. self-excess with a closed generator) are imputed with
the training median and flagged with an indicator column.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from trix.config import ReasonConfig
from trix.ramp.inference import RampResult
from trix.trix_l.scores import TrixLScore
from trix.utils import logit, sigmoid

FEATURE_FNS = {
    "energy": lambda t, r: t.energy if t else np.nan,
    "self_excess": lambda t, r: t.self_excess if t else np.nan,
    "alpha": lambda t, r: t.alpha if t else np.nan,
    "ramp_logit_pfalse": lambda t, r: float(logit(r.p_false)) if r else np.nan,
    "incoherence": lambda t, r: r.incoherence if r else np.nan,
    "ramp_gap": lambda t, r: (r.p_false_self - r.p_false) if (r and r.p_false_self is not None) else np.nan,
}


def build_features(claim_ids: list[str], trixl: dict[str, TrixLScore] | None, ramp: dict[str, RampResult] | None,
                   features: list[str]) -> np.ndarray:
    trixl, ramp = trixl or {}, ramp or {}
    X = np.full((len(claim_ids), len(features)), np.nan)
    for i, cid in enumerate(claim_ids):
        t, r = trixl.get(cid), ramp.get(cid)
        for j, f in enumerate(features):
            X[i, j] = FEATURE_FNS[f](t, r)
    return X


@dataclass
class LogisticFusion:
    l2: float = 1.0
    max_iter: int = 100
    seed: int = 42
    coef_: Optional[np.ndarray] = None
    intercept_: float = 0.0
    medians_: Optional[np.ndarray] = None
    mean_: Optional[np.ndarray] = None
    std_: Optional[np.ndarray] = None
    keep_: Optional[np.ndarray] = None
    feature_names: list[str] = field(default_factory=list)

    def _prep(self, X: np.ndarray, fit: bool) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        miss = np.isnan(X)
        if fit:
            med = np.nanmedian(np.where(np.all(miss, axis=0), 0.0, X), axis=0)
            self.medians_ = np.where(np.isnan(med), 0.0, med)
            self.keep_ = miss.any(axis=0)
        Xi = np.where(miss, self.medians_[None, :], X)
        Z = np.hstack([Xi, miss[:, self.keep_].astype(float)])
        if fit:
            self.mean_ = Z.mean(axis=0)
            sd = Z.std(axis=0)
            self.std_ = np.where(sd < 1e-8, 1.0, sd)
        return (Z - self.mean_) / self.std_

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticFusion":
        Z = self._prep(X, fit=True)
        y = np.asarray(y, dtype=float)
        n, k = Z.shape
        A = np.hstack([np.ones((n, 1)), Z])
        rng = np.random.default_rng(self.seed)
        w = rng.normal(scale=0.01, size=k + 1)
        reg = self.l2 * np.eye(k + 1)
        reg[0, 0] = 0.0
        for _ in range(self.max_iter):
            p = sigmoid(A @ w)
            g = A.T @ (p - y) + reg @ w
            H = A.T @ (A * (p * (1 - p))[:, None]) + reg + 1e-9 * np.eye(k + 1)
            step = np.linalg.solve(H, g)
            w -= step
            if np.max(np.abs(step)) < 1e-8:
                break
        self.intercept_, self.coef_ = float(w[0]), w[1:]
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        Z = self._prep(X, fit=False)
        return self.intercept_ + Z @ self.coef_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.decision_function(X))

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "LogisticFusion":
        obj = cls(l2=d["l2"], max_iter=d["max_iter"], seed=d["seed"], feature_names=d.get("feature_names", []))
        obj.intercept_ = d["intercept_"]
        for k in ("coef_", "medians_", "mean_", "std_", "keep_"):
            if d.get(k) is not None:
                setattr(obj, k, np.asarray(d[k], dtype=bool if k == "keep_" else float))
        return obj


# --------------------------------------------------------------------------- #
# Reasons
# --------------------------------------------------------------------------- #
STABLE_WRONG = "stable_wrong_belief"
CONFABULATION = "confabulation"
GENERATOR_ONLY = "generator_only_belief"
CONTEXT_UNSUPPORTED = "context_unsupported"
OTHER = "irregular_support"


class ReasonAssigner:
    """Maps instrument outputs to the four flag reasons of Table 17.

    Incoherence is on a per-observation log-likelihood scale whose range
    depends on the calibration, so its low / high cut-offs are quantiles of
    the scored pool (``fit``) rather than absolute numbers.
    """

    def __init__(self, cfg: ReasonConfig | None = None):
        self.cfg = cfg or ReasonConfig()
        self.inc_low = 0.0
        self.inc_high = 1.0

    def fit(self, ramp: dict[str, RampResult]) -> "ReasonAssigner":
        vals = np.array([r.incoherence for r in ramp.values() if np.isfinite(r.incoherence)])
        if vals.size:
            self.inc_low = float(np.quantile(vals, self.cfg.incoherence_low_q))
            self.inc_high = float(np.quantile(vals, self.cfg.incoherence_high_q))
        return self

    def reason(self, t: TrixLScore | None, r: RampResult | None) -> str:
        c = self.cfg
        if t is not None and t.family_profile.get("context", 0.0) > c.context_share_high:
            return CONTEXT_UNSUPPORTED
        if r is not None and np.isfinite(r.incoherence):
            if r.p_false > c.p_false_high and r.incoherence < self.inc_low:
                return STABLE_WRONG
            if r.incoherence > self.inc_high:
                return CONFABULATION
        if t is not None and np.isfinite(t.self_excess) and t.self_excess > c.self_excess_high:
            return GENERATOR_ONLY
        if r is not None and r.p_false > c.p_false_high:
            return STABLE_WRONG
        return OTHER

    def explain(self, t: TrixLScore | None, r: RampResult | None) -> str:
        reason = self.reason(t, r)
        extra = t.explanation() if t is not None else ""
        return f"{reason}" + (f" ({extra})" if extra else "")
