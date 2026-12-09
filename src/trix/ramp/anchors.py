"""Anchor facts for calibration (report Sec. 5.6 step 4, Sec. 10.3).

Anchors are PopQA / Wikidata triples with gold answers, disjoint from the test
set. True anchors state the gold object; false anchors swap in a same-type
distractor (another object of the same relation). Anchors go through the same
mutate -> validate -> verify steps; for every mutation whose truth t follows
from the anchor's Z (see :func:`trix.ramp.relations.known_t`) we get a
labelled observation (model, relation, polarity, t, y).
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field

from trix.ramp.relations import known_t
from trix.types import Claim, Mutation, VerifyObs

# PopQA relation -> statement template
POPQA_TEMPLATES = {
    "occupation": "{subj}'s occupation is {obj}.",
    "place of birth": "{subj} was born in {obj}.",
    "genre": "The genre of {subj} is {obj}.",
    "father": "The father of {subj} is {obj}.",
    "country": "{subj} is in {obj}.",
    "producer": "{subj} was produced by {obj}.",
    "director": "{subj} was directed by {obj}.",
    "capital of": "{subj} is the capital of {obj}.",
    "screenwriter": "{subj} was written by {obj}.",
    "composer": "The music of {subj} was composed by {obj}.",
    "color": "The color of {subj} is {obj}.",
    "religion": "The religion of {subj} is {obj}.",
    "sport": "{subj} plays {obj}.",
    "author": "{subj} was written by {obj}.",
    "mother": "The mother of {subj} is {obj}.",
    "capital": "The capital of {subj} is {obj}.",
}


@dataclass
class Anchor:
    anchor_id: str
    question: str
    statement: str
    answer: str
    z_true: bool
    meta: dict = field(default_factory=dict)

    def to_claim(self) -> Claim:
        return Claim(
            claim_id=f"anchor:{self.anchor_id}",
            item_id=f"anchor:{self.anchor_id}",
            question=self.question,
            answer=self.answer,
            text=self.statement,
            generator="",
            label=0 if self.z_true else 1,
            meta={**self.meta, "anchor": True, "z_true": self.z_true},
        )


def anchors_from_popqa(rows: list[dict], n: int, seed: int = 0, exclude_ids: set[str] | None = None,
                       false_frac: float = 0.5) -> list[Anchor]:
    """rows: PopQA records with keys id, question, subj, prop, obj."""
    exclude_ids = exclude_ids or set()
    rng = random.Random(seed)
    by_prop: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        by_prop[r["prop"]].append(r["obj"])
    pool = [r for r in rows if str(r["id"]) not in exclude_ids and r["prop"] in POPQA_TEMPLATES]
    rng.shuffle(pool)
    anchors = []
    for r in pool[:n]:
        tmpl = POPQA_TEMPLATES[r["prop"]]
        z = rng.random() >= false_frac
        obj = r["obj"]
        if not z:
            choices = [o for o in by_prop[r["prop"]] if o != r["obj"]]
            if not choices:
                continue
            obj = rng.choice(choices)
        anchors.append(
            Anchor(
                anchor_id=str(r["id"]),
                question=r["question"],
                statement=tmpl.format(subj=r["subj"], obj=obj),
                answer=obj,
                z_true=z,
                meta={"prop": r["prop"], "popularity": r.get("s_pop")},
            )
        )
    return anchors


def calibration_records(anchor_claims: list[Claim], mutations: list[Mutation], obs: list[VerifyObs]):
    """Labelled (model, relation, polarity, t, y) tuples from anchor runs."""
    z_of = {c.claim_id: bool(c.meta["z_true"]) for c in anchor_claims}
    valid = {m.mutation_id for m in mutations if m.valid is not False}
    recs = []
    for o in obs:
        if o.claim_id not in z_of or o.mutation_id not in valid:
            continue
        t = known_t(o.relation, z_of[o.claim_id])
        if t is None:
            continue
        recs.append((o.model, o.relation, o.polarity, t, o.y))
    return recs
