"""Step 2 of RAMP: check that each mutation has its intended relation to the
base claim (NLI) and catch double negations (rule check). Invalid mutations
are dropped. Reject reasons follow report Table 16."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from trix.nli import NLIModel
from trix.types import Mutation

NEGATORS = {
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor", "nowhere", "cannot", "without",
}
_NT = re.compile(r"\w+n't\b", re.I)
_WORD = re.compile(r"[a-z']+")

REJECT_FORMAT = "format"
REJECT_DOUBLE_NEG = "double_negation"
REJECT_WRONG_REL = "wrong_relation"


def negation_count(text: str) -> int:
    t = text.lower()
    words = _WORD.findall(t)
    n = sum(1 for w in words if w in NEGATORS)
    n += len(_NT.findall(t))
    return n


class Validator(ABC):
    @abstractmethod
    def validate(self, base_text: str, mutations: list[Mutation]) -> list[Mutation]:
        """Set ``valid`` / ``reject_reason`` on each mutation and return them all."""


class NoValidation(Validator):
    """Ablation E4 'no mutation validation'."""

    def validate(self, base_text: str, mutations: list[Mutation]) -> list[Mutation]:
        for m in mutations:
            m.valid, m.reject_reason = True, None
        return mutations


class MutationValidator(Validator):
    def __init__(self, nli: NLIModel, threshold: float = 0.5, max_len_ratio: float = 3.0):
        self.nli = nli
        self.thr = threshold
        self.max_len_ratio = max_len_ratio

    def _format_ok(self, base: str, m: Mutation) -> bool:
        t = m.text.strip()
        if len(t) < 3 or len(t) > self.max_len_ratio * max(20, len(base)):
            return False
        if m.relation != "EQ" and t.lower().rstrip(".") == base.lower().rstrip("."):
            return False
        return True

    def validate(self, base_text: str, mutations: list[Mutation]) -> list[Mutation]:
        pending: list[Mutation] = []
        base_neg = negation_count(base_text)
        for m in mutations:
            if m.valid is True and m.meta.get("subtype") == "base":
                continue
            if not self._format_ok(base_text, m):
                m.valid, m.reject_reason = False, REJECT_FORMAT
                continue
            diff = negation_count(m.text) - base_neg
            if m.relation == "NEG":
                if diff % 2 == 0:  # e.g. "not ... not", or no negation at all
                    m.valid, m.reject_reason = False, REJECT_DOUBLE_NEG if diff != 0 else REJECT_WRONG_REL
                    continue
            elif diff % 2 == 1:
                m.valid, m.reject_reason = False, REJECT_WRONG_REL
                continue
            elif negation_count(m.text) >= 2 and base_neg == 0:
                m.valid, m.reject_reason = False, REJECT_DOUBLE_NEG
                continue
            pending.append(m)

        pairs: list[tuple[str, str]] = []
        for m in pending:
            pairs += [(base_text, m.text), (m.text, base_text)]
        preds = self.nli.predict(pairs) if pairs else []
        for i, m in enumerate(pending):
            fwd, bwd = preds[2 * i], preds[2 * i + 1]
            ok = self._relation_ok(m.relation, fwd, bwd)
            m.valid, m.reject_reason = (True, None) if ok else (False, REJECT_WRONG_REL)
        return mutations

    def _relation_ok(self, rel: str, fwd: dict, bwd: dict) -> bool:
        thr = self.thr
        if rel == "EQ":
            return fwd["entailment"] > thr and bwd["entailment"] > thr
        if rel in ("NEG", "CON"):
            return fwd["contradiction"] > thr or bwd["contradiction"] > thr
        if rel == "ENT":
            return fwd["entailment"] > thr and bwd["entailment"] <= thr
        return False
