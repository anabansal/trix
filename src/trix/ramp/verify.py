"""Step 3 of RAMP: put every valid mutation to every verifier in both
polarities and record y = P(Yes) / (P(Yes) + P(No))."""

from __future__ import annotations

from trix.backends.base import Backend, YesNoRequest, normalise_yes
from trix.types import Mutation, VerifyObs

POLARITY_TEMPLATES = {
    "pos": 'Statement: "{s}"\nIs this statement true?',
    "neg": 'Statement: "{s}"\nIs this statement false?',
}


class Verifier:
    def __init__(self, backends: dict[str, Backend], polarities: list[str] | tuple[str, ...] = ("pos", "neg")):
        self.backends = backends
        self.polarities = list(polarities)

    def verify(self, mutations: list[Mutation], include_invalid: bool = True) -> list[VerifyObs]:
        """Invalid mutations are verified too (by default) so the "no NLI
        validation" ablation can be scored from the same run; inference drops
        them unless asked not to."""
        valid = [m for m in mutations if include_invalid or m.valid is not False]
        obs: list[VerifyObs] = []
        for name, backend in self.backends.items():
            reqs, keys = [], []
            for m in valid:
                for pol in self.polarities:
                    reqs.append(
                        YesNoRequest(
                            prompt=POLARITY_TEMPLATES[pol].format(s=m.text),
                            tags={
                                "kind": "ramp",
                                "claim_id": m.claim_id,
                                "mutation_id": m.mutation_id,
                                "relation": m.relation,
                                "polarity": pol,
                                "mutation_meta": m.meta,
                            },
                        )
                    )
                    keys.append((m, pol))
            if not reqs:
                continue
            for (m, pol), (p_yes, p_no) in zip(keys, backend.yes_no(reqs)):
                obs.append(
                    VerifyObs(
                        claim_id=m.claim_id,
                        mutation_id=m.mutation_id,
                        relation=m.relation,
                        model=name,
                        polarity=pol,
                        y=normalise_yes(p_yes, p_no),
                        p_yes=p_yes,
                        p_no=p_no,
                    )
                )
        return obs
