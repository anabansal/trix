"""Probability-based baselines.

* TokenLogProb - negative mean token log-probability of the answer under the
  original prompt (the generator if open-weight, else the first scorer). This
  is the simple token-probability baseline; full CCP (Fadeeva et al., 2024)
  additionally marginalises over NLI-equivalent alternatives at each claim
  token and is not reimplemented here.
* PTrue - Kadavath-style "Is the proposed answer true?" -> P(No).
* LLMJudge - the same question asked of a separate (stronger) judge model.
"""

from __future__ import annotations

from trix.backends.base import Backend, ForcedRequest, YesNoRequest, normalise_yes
from trix.baselines.base import Baseline
from trix.families import ORIGINAL_PROMPT_ID, QA_TEMPLATE
from trix.types import Cell, Claim

PTRUE_PROMPT = "Question: {q}\nProposed answer: {a}\nIs the proposed answer correct?"
JUDGE_PROMPT = (
    "You are a strict fact-checker. Question: {q}\nAnswer given by an assistant: {a}\n"
    "Is this answer factually correct?"
)


class TokenLogProb(Baseline):
    name = "token_logprob"

    def __init__(self, backend: Backend, first_token: bool = False):
        assert backend.supports_forced, "TokenLogProb needs an open-weight model"
        self.backend = backend
        self.first_token = first_token

    def score(self, claims: list[Claim]) -> dict[str, float]:
        reqs = [ForcedRequest(QA_TEMPLATE.format(q=c.question), c.answer, {"claim_id": c.claim_id,
                              "family": "neutral", "prompt_id": ORIGINAL_PROMPT_ID, "kind": "trixl_forced"})
                for c in claims]
        out = self.backend.forced(reqs)
        return {c.claim_id: -(ts.first if self.first_token else ts.mean) for c, ts in zip(claims, out)}


def token_logprob_from_cells(cells: list[Cell], generators: dict[str, str], fallback_model: str | None = None) -> dict[str, float]:
    """Same baseline read from already-collected TRIX-L cells (no extra calls)."""
    out: dict[str, float] = {}
    by = {(c.claim_id, c.model): c for c in cells if c.prompt_id == ORIGINAL_PROMPT_ID}
    for cid, gen in generators.items():
        cell = by.get((cid, gen)) or (by.get((cid, fallback_model)) if fallback_model else None)
        if cell is not None:
            out[cid] = -cell.support
    return out


class _YesNoBaseline(Baseline):
    template = PTRUE_PROMPT

    def __init__(self, backend: Backend):
        self.backend = backend

    def score(self, claims: list[Claim]) -> dict[str, float]:
        reqs = [YesNoRequest(self.template.format(q=c.question, a=c.answer), {"claim_id": c.claim_id, "kind": self.name})
                for c in claims]
        return {c.claim_id: 1.0 - normalise_yes(*p) for c, p in zip(claims, self.backend.yes_no(reqs))}


class PTrue(_YesNoBaseline):
    name = "p_true"
    template = PTRUE_PROMPT


class LLMJudge(_YesNoBaseline):
    name = "llm_judge"
    template = JUDGE_PROMPT
