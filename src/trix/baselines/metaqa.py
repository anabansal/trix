"""MetaQA re-implementation (Yang et al., FSE 2025), the method closest to RAMP.

A single LLM generates synonym and antonym mutations of its own answer and
verifies each with Yes / No / Not sure. Synonym answers score Yes=0, No=1;
antonym answers Yes=1, No=0; Not sure=0.5. The response is flagged when the
mean score S >= theta (default 0.5). Contraries count as antonyms (negations).

``metaqa_from_obs`` gives a cheap approximation from already-collected RAMP
observations (generator only, positive polarity, soft votes, CON as NEG).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from trix.backends.base import Backend, GenRequest
from trix.baselines.base import Baseline
from trix.ramp.mutate import LLMMutator
from trix.types import Claim, VerifyObs

VERIFY_PROMPT = 'Statement: "{s}"\nIs this statement true? Answer with exactly one of: Yes, No, Not sure.'


def _parse(text: str) -> float:
    t = text.strip().lower()
    if t.startswith("not sure") or "not sure" in t[:20]:
        return 0.5
    if t.startswith("yes"):
        return 1.0
    if t.startswith("no"):
        return 0.0
    return 0.5


class MetaQA(Baseline):
    name = "metaqa"

    def __init__(self, generators: dict[str, Backend], per_type: int = 3, threshold: float = 0.5, seed: int = 42):
        self.generators = generators
        self.per_type = per_type
        self.threshold = threshold
        self.seed = seed

    def score(self, claims: list[Claim]) -> dict[str, float]:
        out = {}
        for c in claims:
            gen = self.generators[c.generator]
            mutator = LLMMutator(gen, seed=self.seed)  # self-generated mutations
            syn = mutator.mutate(c, "EQ", self.per_type)
            ant = mutator.mutate(c, "NEG", self.per_type) + mutator.mutate(c, "CON", self.per_type)
            scores = []
            for muts, is_syn in ((syn, True), (ant, False)):
                if not muts:
                    continue
                answers = gen.generate([GenRequest(prompt=VERIFY_PROMPT.format(s=m.text), max_new_tokens=4)
                                        for m in muts])
                for (ans,) in answers:
                    yes = _parse(ans)
                    scores.append(1.0 - yes if is_syn else yes)
            out[c.claim_id] = float(np.mean(scores)) if scores else 0.5
        return out


def metaqa_from_obs(obs: list[VerifyObs], generators: dict[str, str]) -> dict[str, float]:
    groups: dict[str, list[float]] = defaultdict(list)
    for o in obs:
        if o.model != generators.get(o.claim_id) or o.polarity != "pos":
            continue
        groups[o.claim_id].append(1.0 - o.y if o.relation in ("EQ", "ENT") else o.y)
    return {cid: float(np.mean(v)) for cid, v in groups.items()}
