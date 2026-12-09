"""Robust main-effects fit of report Eq. (1):

    s(c, p, m) = mu + alpha_c + beta_p + gamma_m + delta_{f(p), m} + r(c, p, m)

* alpha_c   - how easy the claim is in general (absorbs rare-but-correct facts)
* beta_p    - how hard prompt p is
* gamma_m   - how model m behaves
* delta_f,m - family x model bias ("Llama is weak at negation")
* r         - claim-specific interaction: the hallucination signal

beta, gamma, delta are learned once on an unlabelled pool with a robust
backfitting procedure (Tukey's median polish generalised to this layout, or a
Huber M-estimate). At scoring time they are frozen; alpha_c is re-estimated
for each new claim from its own cells and the remainder is r.

Missing cells (e.g. no context family for a closed-book claim) are allowed:
the fit works on the long format and every update uses only observed cells.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from trix.types import Cell
from trix.utils import huber_location, mad_scale

SEP = "||"


def _loc(x: np.ndarray, method: str, scale: float) -> float:
    if x.size == 0:
        return 0.0
    if method == "median_polish":
        return float(np.median(x))
    if method == "huber":
        return huber_location(x, scale=scale)
    if method == "mean":  # non-robust least squares; for comparison only
        return float(np.mean(x))
    raise ValueError(f"unknown method {method!r}")


def _group_loc(values: np.ndarray, idx: np.ndarray, n: int, method: str, scale: float) -> np.ndarray:
    out = np.zeros(n)
    order = np.argsort(idx, kind="stable")
    sidx, svals = idx[order], values[order]
    bounds = np.searchsorted(sidx, np.arange(n + 1))
    for g in range(n):
        lo, hi = bounds[g], bounds[g + 1]
        if hi > lo:
            out[g] = _loc(svals[lo:hi], method, scale)
    return out


@dataclass
class EffectsModel:
    mu: float
    beta: dict[str, float]
    gamma: dict[str, float]
    delta: dict[str, float]  # key f"{family}||{model}"
    family_of: dict[str, str]  # prompt_id -> family
    family_scale: dict[str, float]  # per-family standardisation divisor
    scale: float  # robust residual scale s_r
    method: str = "median_polish"
    use_delta: bool = True
    n_fit_cells: int = 0
    iterations: int = 0
    extra: dict = field(default_factory=dict)

    def standardise(self, family: str, value: float) -> float:
        return value / self.family_scale.get(family, 1.0)

    def expected(self, prompt_id: str, family: str, model: str) -> float:
        """Expected support excluding alpha_c (unknown prompts/models -> 0 effect)."""
        e = self.mu + self.beta.get(prompt_id, 0.0) + self.gamma.get(model, 0.0)
        if self.use_delta:
            e += self.delta.get(f"{family}{SEP}{model}", 0.0)
        return e

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EffectsModel":
        return cls(**d)


@dataclass
class ClaimResiduals:
    claim_id: str
    alpha: float
    prompt_ids: list[str]
    families: list[str]
    models: list[str]
    residuals: np.ndarray  # standardised residuals r(c, p, m), same order


class InteractionDecomposer:
    def __init__(self, method: str = "median_polish", use_delta: bool = True, standardize: bool = True,
                 max_iter: int = 100, tol: float = 1e-6):
        self.method = method
        self.use_delta = use_delta
        self.standardize = standardize
        self.max_iter = max_iter
        self.tol = tol

    # ------------------------------------------------------------------ #
    def fit(self, cells: list[Cell]) -> EffectsModel:
        cells = [c for c in cells if np.isfinite(c.support)]
        if not cells:
            raise ValueError("no finite cells to fit")
        family_of = {c.prompt_id: c.family for c in cells}

        family_scale: dict[str, float] = {}
        if self.standardize:
            by_fam: dict[str, list[float]] = {}
            for c in cells:
                by_fam.setdefault(c.family, []).append(c.support)
            family_scale = {f: mad_scale(v, floor=1e-3) for f, v in by_fam.items()}

        claims = sorted({c.claim_id for c in cells})
        prompts = sorted(family_of)
        models = sorted({c.model for c in cells})
        fms = sorted({f"{c.family}{SEP}{c.model}" for c in cells})
        ci = _index(cells, "claim_id", claims)
        pi = _index(cells, "prompt_id", prompts)
        mi = _index(cells, "model", models)
        fm_lookup = {k: i for i, k in enumerate(fms)}
        fmi = np.array([fm_lookup[f"{c.family}{SEP}{c.model}"] for c in cells], dtype=int)
        y = np.array([c.support / family_scale.get(c.family, 1.0) for c in cells], dtype=float)

        scale0 = mad_scale(y)
        mu = _loc(y, self.method, scale0)
        a, b, g, d = np.zeros(len(claims)), np.zeros(len(prompts)), np.zeros(len(models)), np.zeros(len(fms))
        effects = [(a, ci), (b, pi), (g, mi)] + ([(d, fmi)] if self.use_delta else [])

        r = y - mu
        prev = np.inf
        it = 0
        for it in range(1, self.max_iter + 1):
            scale = mad_scale(r)
            for eff, idx in effects:
                partial = r + eff[idx]
                new = _group_loc(partial, idx, len(eff), self.method, scale)
                r = partial - new[idx]
                eff[:] = new
            mu = self._recentre(mu, a, b, g, d, prompts, models, fms, family_of)
            obj = float(np.sum(np.abs(r)))
            if abs(prev - obj) <= self.tol * max(1.0, obj):
                break
            prev = obj

        # Residuals are invariant to recentring; recompute for safety.
        r = y - (mu + a[ci] + b[pi] + g[mi] + (d[fmi] if self.use_delta else 0.0))
        return EffectsModel(
            mu=float(mu),
            beta={p: float(v) for p, v in zip(prompts, b)},
            gamma={m: float(v) for m, v in zip(models, g)},
            delta={k: float(v) for k, v in zip(fms, d)} if self.use_delta else {},
            family_of=family_of,
            family_scale=family_scale,
            scale=mad_scale(r),
            method=self.method,
            use_delta=self.use_delta,
            n_fit_cells=len(cells),
            iterations=it,
            extra={"n_claims": len(claims)},
        )

    def _recentre(self, mu, a, b, g, d, prompts, models, fms, family_of) -> float:
        """Move group medians into coarser terms; a pure reparametrisation."""
        if self.use_delta and len(d):
            fam_model = [k.split(SEP) for k in fms]
            for j, m in enumerate(models):
                ks = [i for i, (_, mm) in enumerate(fam_model) if mm == m]
                if ks:
                    shift = float(np.median(d[ks]))
                    d[ks] -= shift
                    g[j] += shift
            fams = sorted({f for f, _ in fam_model})
            for f in fams:
                ks = [i for i, (ff, _) in enumerate(fam_model) if ff == f]
                shift = float(np.median(d[ks]))
                d[ks] -= shift
                for pj, p in enumerate(prompts):
                    if family_of[p] == f:
                        b[pj] += shift
        for eff in (g, b, a):
            if len(eff):
                shift = float(np.median(eff))
                eff -= shift
                mu += shift
        return mu

    # ------------------------------------------------------------------ #
    def transform(self, model: EffectsModel, cells: list[Cell]) -> dict[str, ClaimResiduals]:
        """Frozen beta/gamma/delta; alpha_c and r re-estimated per claim."""
        by_claim: dict[str, list[Cell]] = {}
        for c in cells:
            if np.isfinite(c.support):
                by_claim.setdefault(c.claim_id, []).append(c)
        out = {}
        for cid, cs in by_claim.items():
            e = np.array([model.standardise(c.family, c.support) - model.expected(c.prompt_id, c.family, c.model)
                          for c in cs])
            alpha = _loc(e, model.method, model.scale)
            out[cid] = ClaimResiduals(
                claim_id=cid,
                alpha=float(alpha),
                prompt_ids=[c.prompt_id for c in cs],
                families=[c.family for c in cs],
                models=[c.model for c in cs],
                residuals=e - alpha,
            )
        return out


def _index(cells: list[Cell], attr: str, keys: list[str]) -> np.ndarray:
    lookup = {k: i for i, k in enumerate(keys)}
    return np.array([lookup[getattr(c, attr)] for c in cells], dtype=int)
