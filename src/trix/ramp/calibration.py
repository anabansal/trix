"""Step 4 of RAMP: class-conditional likelihoods L_{m,tau,pi}(y | t).

For each verifier m, relation type tau and polarity pi a Beta density is fit
to the verifier's answers on anchor facts whose mutation truth t is known.
These absorb yes-bias, negation bias and false-bias without labels on the
target data. Sparse cells back off to (m, pi, t), then to a global default.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from trix.utils import read_json, write_json


@dataclass
class BetaParams:
    a: float
    b: float

    def logpdf(self, y: float, eps: float = 1e-3) -> float:
        y = min(max(y, eps), 1.0 - eps)
        return (
            (self.a - 1.0) * math.log(y)
            + (self.b - 1.0) * math.log1p(-y)
            - (math.lgamma(self.a) + math.lgamma(self.b) - math.lgamma(self.a + self.b))
        )


def fit_beta(ys, eps: float = 1e-3, min_conc: float = 0.5, max_param: float = 200.0) -> BetaParams:
    """Beta MLE (scipy if available) initialised by the method of moments."""
    y = np.clip(np.asarray(ys, dtype=float), eps, 1.0 - eps)
    m = float(np.mean(y))
    v = max(float(np.var(y)), 1e-4)
    common = max(m * (1.0 - m) / v - 1.0, min_conc)
    a, b = m * common, (1.0 - m) * common
    try:
        from scipy import stats

        a_ml, b_ml, _, _ = stats.beta.fit(y, a, b, floc=0, fscale=1)
        if np.isfinite(a_ml) and np.isfinite(b_ml):
            a, b = a_ml, b_ml
    except Exception:
        pass
    return BetaParams(float(np.clip(a, 0.05, max_param)), float(np.clip(b, 0.05, max_param)))


Key = tuple[str, str, str, bool]  # (model, relation, polarity, t)


class Likelihood:
    """Interface used by :class:`trix.ramp.inference.RampInference`."""

    def loglik(self, model: str, relation: str, polarity: str, t: bool, y: float) -> float:
        raise NotImplementedError


class UncalibratedLikelihood(Likelihood):
    """Ablation E4 'no anchor calibration': take the verifier at its word.
    pos ("is it true?"):  t=True -> Beta(k,1),  t=False -> Beta(1,k)
    neg ("is it false?"): reversed."""

    def __init__(self, strength: float = 3.0, eps: float = 1e-3):
        self.hi = BetaParams(strength, 1.0)
        self.lo = BetaParams(1.0, strength)
        self.eps = eps

    def loglik(self, model, relation, polarity, t, y):
        yes_means_true = polarity == "pos"
        dist = self.hi if (t == yes_means_true) else self.lo
        return dist.logpdf(y, self.eps)


class Calibration(Likelihood):
    def __init__(self, params: dict[Key, BetaParams], pooled: dict[tuple, BetaParams],
                 default: dict[tuple, BetaParams], eps: float = 1e-3, counts: dict | None = None):
        self.params = params
        self.pooled = pooled
        self.default = default
        self.eps = eps
        self.counts = counts or {}

    @classmethod
    def fit(cls, records: list[tuple[str, str, str, bool, float]], min_n: int = 20, eps: float = 1e-3) -> "Calibration":
        """records: (model, relation, polarity, t, y) from anchor facts."""
        groups: dict[Key, list[float]] = defaultdict(list)
        pooled_g: dict[tuple, list[float]] = defaultdict(list)
        default_g: dict[tuple, list[float]] = defaultdict(list)
        for model, rel, pol, t, y in records:
            groups[(model, rel, pol, bool(t))].append(y)
            pooled_g[(model, pol, bool(t))].append(y)
            default_g[(pol, bool(t))].append(y)
        params = {k: fit_beta(v, eps) for k, v in groups.items() if len(v) >= min_n}
        pooled = {k: fit_beta(v, eps) for k, v in pooled_g.items() if len(v) >= min_n}
        unc = UncalibratedLikelihood()
        default = {}
        for pol in ("pos", "neg"):
            for t in (True, False):
                ys = default_g.get((pol, t), [])
                if len(ys) >= min_n:
                    default[(pol, t)] = fit_beta(ys, eps)
                else:
                    default[(pol, t)] = unc.hi if (t == (pol == "pos")) else unc.lo
        counts = {"|".join(map(str, k)): len(v) for k, v in groups.items()}
        return cls(params, pooled, default, eps, counts)

    def get(self, model: str, relation: str, polarity: str, t: bool) -> BetaParams:
        return (
            self.params.get((model, relation, polarity, t))
            or self.pooled.get((model, polarity, t))
            or self.default[(polarity, t)]
        )

    def loglik(self, model, relation, polarity, t, y):
        return self.get(model, relation, polarity, bool(t)).logpdf(y, self.eps)

    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict:
        def enc(d):
            return {"|".join(map(str, k)): [v.a, v.b] for k, v in d.items()}

        return {"params": enc(self.params), "pooled": enc(self.pooled), "default": enc(self.default),
                "eps": self.eps, "counts": self.counts}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        def dec(m):
            out = {}
            for k, (a, b) in m.items():
                parts = k.split("|")
                parts[-1] = parts[-1] == "True"
                out[tuple(parts)] = BetaParams(a, b)
            return out

        return cls(dec(d["params"]), dec(d["pooled"]), dec(d["default"]), d.get("eps", 1e-3), d.get("counts"))

    def save(self, path: str | Path) -> None:
        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        return cls.from_dict(read_json(path))
