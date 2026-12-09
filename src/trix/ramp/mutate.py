"""Step 1 of RAMP: generate 2-3 typed mutations per relation from templates."""

from __future__ import annotations

from abc import ABC, abstractmethod

from trix.backends.base import Backend, GenRequest
from trix.ramp.relations import Relation
from trix.types import Claim, Mutation
from trix.utils import extract_json, stable_seed

_COMMON = (
    "Base statement: \"{s}\"\n"
    "Return a JSON list of {k} strings and nothing else. Each string must be a complete, standalone sentence."
)

MUTATION_PROMPTS = {
    Relation.EQ: (
        "Rewrite the base statement so that it means exactly the same thing. Give {k_half} rewrites that replace "
        "words with synonyms (lexical) and {k_half} that reorder the sentence so a different entity is the "
        "subject (inversion). Return a JSON list of objects {{\"type\": \"lexical\"|\"inversion\", \"text\": ...}}.\n"
        "Base statement: \"{s}\""
    ),
    Relation.NEG: (
        "Write the exact negation of the base statement: a sentence that is true if and only if the base "
        "statement is false. Use a single negation and never a double negation. Vary the wording across items.\n"
        + _COMMON
    ),
    Relation.CON: (
        "Write contraries of the base statement: sentences that cannot be true at the same time as the base "
        "statement, but could both be false with it (e.g. replace the key entity, number or date by a different "
        "specific one). Do not use the word 'not'.\n" + _COMMON
    ),
    Relation.ENT: (
        "Write strictly weaker statements that follow logically from the base statement but say less (e.g. "
        "replace a city by its country, an exact year by its decade, a specific number by a range that contains "
        "it). They must be true whenever the base statement is true.\n" + _COMMON
    ),
}


class Mutator(ABC):
    @abstractmethod
    def mutate(self, claim: Claim, relation: str, k: int) -> list[Mutation]:
        ...


class LLMMutator(Mutator):
    def __init__(self, backend: Backend, temperature: float = 0.7, seed: int = 42):
        self.backend = backend
        self.temperature = temperature
        self.seed = seed

    def mutate(self, claim: Claim, relation: str, k: int) -> list[Mutation]:
        rel = Relation(relation)
        prompt = MUTATION_PROMPTS[rel].format(s=claim.text, k=k, k_half=max(1, (k + 1) // 2))
        seed = stable_seed(self.seed, claim.claim_id, relation)
        raw = self.backend.generate(
            [GenRequest(prompt=prompt, temperature=self.temperature, max_new_tokens=384, seed=seed,
                        tags={"claim_id": claim.claim_id, "kind": "mutate", "relation": relation})]
        )[0][0]
        try:
            items = extract_json(raw)
        except ValueError:
            items = [line.strip("-*• ").strip() for line in raw.splitlines() if line.strip()]
        out: list[Mutation] = []
        for i, it in enumerate(items if isinstance(items, list) else []):
            meta: dict = {}
            if isinstance(it, dict):
                text = str(it.get("text", "")).strip()
                if rel == Relation.EQ:
                    meta["subtype"] = "inversion" if str(it.get("type", "")).lower().startswith("inv") else "lexical"
            else:
                text = str(it).strip()
                if rel == Relation.EQ:
                    meta["subtype"] = "lexical"
            if text:
                out.append(Mutation(mutation_id=f"{claim.claim_id}|{relation}|{i}", claim_id=claim.claim_id,
                                    relation=relation, text=text, meta=meta))
        if not out and rel == Relation.NEG:
            out = [template_negation(claim)]
        return out[: max(k, 2) if rel == Relation.EQ else k]


def template_negation(claim: Claim) -> Mutation:
    s = claim.text.rstrip(".")
    s = s[0].lower() + s[1:] if s else s
    return Mutation(mutation_id=f"{claim.claim_id}|NEG|t", claim_id=claim.claim_id, relation="NEG",
                    text=f"It is not the case that {s}.", meta={"template": True})


def base_mutation(claim: Claim) -> Mutation:
    """The base claim itself, verified as an EQ item."""
    return Mutation(mutation_id=f"{claim.claim_id}|BASE", claim_id=claim.claim_id, relation="EQ",
                    text=claim.text, valid=True, meta={"subtype": "base"})


def generate_mutations(claim: Claim, mutator: Mutator, relations: list[str], per_type: int,
                       include_base: bool = True) -> list[Mutation]:
    muts: list[Mutation] = [base_mutation(claim)] if include_base else []
    for rel in relations:
        muts.extend(mutator.mutate(claim, rel, per_type))
    return muts
