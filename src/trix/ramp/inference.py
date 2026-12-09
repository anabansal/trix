"""Steps 5-6 of RAMP: Dawid-Skene-style posterior over the claim's truth (Eq. 3).

    P(Z=z | y)  ∝  P(Z=z) * prod_s  sum_t P(t | Z=z, tau_s) * prod_{m,pi} L_{m,tau_s,pi}(y_{s,m,pi} | t)

Each (model, type, polarity) acts as an annotator; all mutations share one
latent truth through the logical constraints. Outputs:

* ``p_false``     - hallucination probability.
* ``incoherence`` - I = -max_Z log P(y | Z), divided by the number of
                    observations so claims with different numbers of
                    mutations are comparable. High when no truth value
                    explains the answers (confabulation).
* ``p_false_self``- P(false) from the generator's own verifications only:
                    MetaQA's implicit generation-verification gap, made explicit.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Optional

from trix.ramp.calibration import Likelihood
from trix.ramp.relations import log_p_t
from trix.types import VerifyObs
from trix.utils import logsumexp


@dataclass
class RampResult:
    claim_id: str
    p_false: float
    incoherence: float
    loglik_true: float
    loglik_false: float
    n_obs: int
    p_false_self: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)


class RampInference:
    def __init__(
        self,
        likelihood: Likelihood,
        prior_false: float = 0.3,
        rho: float = 0.5,
        rho_ent: float = 0.5,
        relation_noise: float = 0.02,
        con_as_neg: bool = False,
        models: Optional[list[str]] = None,
        polarities: Optional[list[str]] = None,
    ):
        self.lik = likelihood
        self.prior_false = prior_false
        self.kw = dict(rho=rho, rho_ent=rho_ent, noise=relation_noise, con_as_neg=con_as_neg)
        self.models = set(models) if models else None
        self.polarities = set(polarities) if polarities else None

    def _filter(self, obs: list[VerifyObs], only_model: Optional[str] = None) -> list[VerifyObs]:
        out = []
        for o in obs:
            if self.models is not None and o.model not in self.models:
                continue
            if self.polarities is not None and o.polarity not in self.polarities:
                continue
            if only_model is not None and o.model != only_model:
                continue
            out.append(o)
        return out

    def _loglik_z(self, obs: list[VerifyObs]) -> tuple[float, float]:
        groups: dict[str, list[VerifyObs]] = defaultdict(list)
        for o in obs:
            groups[o.mutation_id].append(o)
        ll = {True: 0.0, False: 0.0}
        for items in groups.values():
            rel = items[0].relation
            ll_t = {
                t: sum(self.lik.loglik(o.model, rel, o.polarity, t, o.y) for o in items) for t in (True, False)
            }
            for z in (True, False):
                ll[z] += logsumexp([log_p_t(rel, z, t, **self.kw) + ll_t[t] for t in (True, False)])
        return ll[True], ll[False]

    def _posterior(self, ll_true: float, ll_false: float) -> float:
        lf = math.log(self.prior_false) + ll_false
        lt = math.log(1.0 - self.prior_false) + ll_true
        return math.exp(lf - logsumexp([lf, lt]))

    def infer(self, claim_id: str, obs: list[VerifyObs], generator: Optional[str] = None) -> RampResult:
        use = self._filter(obs)
        if not use:
            return RampResult(claim_id, self.prior_false, float("nan"), 0.0, 0.0, 0, None)
        ll_t, ll_f = self._loglik_z(use)
        p_false = self._posterior(ll_t, ll_f)
        incoh = -max(ll_t, ll_f) / len(use)
        p_self = None
        if generator is not None:
            own = self._filter(obs, only_model=generator)
            if own:
                p_self = self._posterior(*self._loglik_z(own))
        return RampResult(claim_id, p_false, incoh, ll_t, ll_f, len(use), p_self)

    def infer_all(self, obs: list[VerifyObs], generators: dict[str, str] | None = None) -> dict[str, RampResult]:
        by_claim: dict[str, list[VerifyObs]] = defaultdict(list)
        for o in obs:
            by_claim[o.claim_id].append(o)
        gens = generators or {}
        return {cid: self.infer(cid, items, gens.get(cid)) for cid, items in by_claim.items()}
