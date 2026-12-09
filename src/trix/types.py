"""Core data records. All are plain dataclasses that round-trip through JSON."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Optional


class _Record:
    def to_dict(self) -> dict:
        return asdict(self)  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls, d: dict):
        names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class QAItem(_Record):
    """One dataset question with its gold answers."""

    item_id: str
    question: str
    gold_answers: list[str]
    context: Optional[list[str]] = None  # retrieved passages (RAG)
    meta: dict[str, Any] = field(default_factory=dict)  # e.g. popularity, dataset


@dataclass
class Claim(_Record):
    """An atomic claim made by the target LLM.

    ``answer`` is the span force-decoded under question-style prompts and
    ``text`` the declarative statement verified under statement-style prompts.
    ``label`` is 1 for a hallucination, 0 for a supported claim, None if unknown.
    """

    claim_id: str
    item_id: str
    question: str
    answer: str
    text: str
    generator: str
    context: Optional[list[str]] = None
    label: Optional[int] = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Prompt(_Record):
    """One cell row of the TRIX-L grid.

    mode="forced": force-decode ``target`` after ``text``; support = mean token log-prob.
    mode="verify": ask Yes/No about ``target``; support = logit P(Yes) if
    ``support_on == "yes"`` else logit P(No) (direction adjustment).
    """

    prompt_id: str
    family: str
    mode: str
    text: str
    target: str
    support_on: str = "answer"  # "answer" | "yes" | "no"
    is_original: bool = False
    relation: Optional[str] = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Cell(_Record):
    """Direction-adjusted support s(c, p, m)."""

    claim_id: str
    prompt_id: str
    family: str
    model: str
    support: float
    tokens: Optional[list[str]] = None
    token_logprobs: Optional[list[float]] = None


@dataclass
class Mutation(_Record):
    """A metamorphic mutation of a base claim with a typed logical relation."""

    mutation_id: str
    claim_id: str
    relation: str  # EQ | NEG | CON | ENT
    text: str
    valid: Optional[bool] = None
    reject_reason: Optional[str] = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerifyObs(_Record):
    """One verifier answer: y = P(Yes) / (P(Yes) + P(No))."""

    claim_id: str
    mutation_id: str
    relation: str
    model: str
    polarity: str  # "pos": "Is this true?"  "neg": "Is this false?"
    y: float
    p_yes: float = float("nan")
    p_no: float = float("nan")
