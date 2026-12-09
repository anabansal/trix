"""Backend interface: every model (open-weight, vLLM, closed API, simulated)
exposes the same three primitives.

* ``forced``   - log-probabilities of a fixed continuation (forced decoding);
                 TRIX-L's main measurement. Needs open weights.
* ``yes_no``   - P(Yes), P(No) for a yes/no question; RAMP and the verify
                 families. Closed models answer with vote frequencies.
* ``generate`` - free-form sampling (answers, mutations, paraphrases, baselines).

Requests carry a ``tags`` dict (claim id, family, relation, polarity ...).
Real backends ignore it; it is used for logging and by the simulator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

YES_NO_INSTRUCTION = "Answer with Yes or No only."

YES_STRINGS = ["Yes", " Yes", "yes", " yes", "YES"]
NO_STRINGS = ["No", " No", "no", " no", "NO"]


@dataclass
class ForcedRequest:
    prompt: str
    continuation: str
    tags: dict[str, Any] = field(default_factory=dict)


@dataclass
class YesNoRequest:
    prompt: str
    tags: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenRequest:
    prompt: str
    n: int = 1
    temperature: float = 0.0
    max_new_tokens: int = 64
    seed: int | None = None
    tags: dict[str, Any] = field(default_factory=dict)


@dataclass
class TokenScores:
    tokens: list[str]
    logprobs: list[float]

    @property
    def mean(self) -> float:
        return sum(self.logprobs) / max(1, len(self.logprobs))

    @property
    def first(self) -> float:
        return self.logprobs[0] if self.logprobs else float("nan")


class Backend(ABC):
    """A named model."""

    name: str = "model"
    supports_forced: bool = False

    def forced(self, reqs: list[ForcedRequest]) -> list[TokenScores]:
        raise NotImplementedError(f"{self.name} does not support forced decoding (closed model?)")

    @abstractmethod
    def yes_no(self, reqs: list[YesNoRequest]) -> list[tuple[float, float]]:
        """Return (P(Yes), P(No)) per request (unnormalised is fine)."""

    @abstractmethod
    def generate(self, reqs: list[GenRequest]) -> list[list[str]]:
        """Return ``req.n`` completions per request."""

    # Convenience wrappers ------------------------------------------------- #
    def generate_one(self, prompt: str, **kw) -> str:
        return self.generate([GenRequest(prompt=prompt, **kw)])[0][0]

    def y(self, prompt: str, **tags) -> float:
        p_yes, p_no = self.yes_no([YesNoRequest(prompt=prompt, tags=tags)])[0]
        return normalise_yes(p_yes, p_no)


def normalise_yes(p_yes: float, p_no: float) -> float:
    tot = p_yes + p_no
    return 0.5 if tot <= 0 else p_yes / tot


def with_yes_no(prompt: str) -> str:
    return f"{prompt.rstrip()}\n{YES_NO_INSTRUCTION}"
