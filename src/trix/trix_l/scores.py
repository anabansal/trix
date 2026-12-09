"""Label-free TRIX-L scores (report Eq. 2) and the family profile.

    E_c = sqrt(mean_{p,m} r(c,p,m)^2) / s_r          interaction energy
    S_c = r(c, p0, m0) / s_r                          self-excess

p0 is the original prompt and m0 the generator. S_c is undefined (NaN) when
the generator is a closed model that cannot be a scorer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from trix.families import ORIGINAL_PROMPT_ID
from trix.trix_l.decompose import ClaimResiduals, EffectsModel


@dataclass
class TrixLScore:
    claim_id: str
    energy: float
    self_excess: float
    alpha: float
    n_cells: int
    family_profile: dict[str, float] = field(default_factory=dict)  # share of residual mass
    model_profile: dict[str, float] = field(default_factory=dict)
    family_signed: dict[str, float] = field(default_factory=dict)  # mean signed residual per family

    def top_families(self, k: int = 2) -> list[str]:
        return [f for f, _ in sorted(self.family_profile.items(), key=lambda kv: -kv[1])[:k]]

    def explanation(self) -> str:
        fams = self.top_families(2)
        models = [m for m, _ in sorted(self.model_profile.items(), key=lambda kv: -kv[1])[:1]]
        bits = []
        if fams:
            bits.append("breaks under " + " and ".join(f.replace("_", " ") for f in fams))
        if models:
            bits.append(f"most irregular for {models[0]}")
        return "; ".join(bits)

    def to_dict(self) -> dict:
        return asdict(self)


def score_claim(res: ClaimResiduals, model: EffectsModel, generator: str | None,
                original_prompt_id: str = ORIGINAL_PROMPT_ID) -> TrixLScore:
    r = res.residuals / model.scale
    energy = float(np.sqrt(np.mean(r**2))) if r.size else float("nan")
    self_excess = float("nan")
    if generator:
        for pid, m, v in zip(res.prompt_ids, res.models, r):
            if pid == original_prompt_id and m == generator:
                self_excess = float(v)
                break
    sq = r**2
    total = float(sq.sum()) or 1.0
    fam_mass: dict[str, float] = {}
    fam_signed: dict[str, list[float]] = {}
    model_mass: dict[str, float] = {}
    for f, m, v, s in zip(res.families, res.models, r, sq):
        fam_mass[f] = fam_mass.get(f, 0.0) + float(s)
        model_mass[m] = model_mass.get(m, 0.0) + float(s)
        fam_signed.setdefault(f, []).append(float(v))
    return TrixLScore(
        claim_id=res.claim_id,
        energy=energy,
        self_excess=self_excess,
        alpha=res.alpha,
        n_cells=int(r.size),
        family_profile={f: v / total for f, v in fam_mass.items()},
        model_profile={m: v / total for m, v in model_mass.items()},
        family_signed={f: float(np.mean(v)) for f, v in fam_signed.items()},
    )


def score_all(residuals: dict[str, ClaimResiduals], model: EffectsModel,
              generators: dict[str, str]) -> dict[str, TrixLScore]:
    return {cid: score_claim(res, model, generators.get(cid)) for cid, res in residuals.items()}
