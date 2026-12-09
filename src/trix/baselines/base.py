"""Baseline interface. Every baseline returns a hallucination score per claim
(higher = more likely hallucinated)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from trix.backends.base import Backend, GenRequest
from trix.families import QA_TEMPLATE
from trix.nli import NLIModel
from trix.types import Claim
from trix.utils import first_line, stable_seed


class Baseline(ABC):
    name: str = "baseline"

    @abstractmethod
    def score(self, claims: list[Claim]) -> dict[str, float]:
        ...


def sample_answers(backend: Backend, question: str, n: int, temperature: float = 1.0, seed: int = 0,
                   max_new_tokens: int = 32) -> list[str]:
    outs = backend.generate([GenRequest(prompt=QA_TEMPLATE.format(q=question), n=n, temperature=temperature,
                                        max_new_tokens=max_new_tokens, seed=stable_seed(seed, question))])[0]
    return [first_line(o).rstrip(".") for o in outs]


def greedy_answer(backend: Backend, question: str, max_new_tokens: int = 32) -> str:
    return first_line(backend.generate_one(QA_TEMPLATE.format(q=question), temperature=0.0,
                                           max_new_tokens=max_new_tokens)).rstrip(".")


def same_answer(question: str, a: str, b: str, nli: NLIModel | None, threshold: float = 0.5) -> bool:
    from trix.data.labeling import alias_match

    if alias_match(a, [b]):
        return True
    if nli is None:
        return False
    sa = f"The answer to '{question}' is {a}."
    sb = f"The answer to '{question}' is {b}."
    return nli.equivalent(sa, sb, threshold)
