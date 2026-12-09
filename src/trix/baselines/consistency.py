"""Consistency-based baselines (black-box)."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from trix.backends.base import Backend
from trix.baselines.base import Baseline, greedy_answer, same_answer, sample_answers
from trix.claims import ClaimBuilder
from trix.nli import NLIModel
from trix.types import Claim


class SemanticEntropy(Baseline):
    """Discrete semantic entropy (Farquhar et al., 2024): sample answers,
    cluster them by bidirectional entailment, entropy of cluster frequencies.
    Scores are also cached in ``self.last`` so the SE ~ 0 subset can be found."""

    name = "semantic_entropy"

    def __init__(self, generator: Backend, nli: NLIModel, n: int = 10, temperature: float = 1.0, seed: int = 42):
        self.gen, self.nli, self.n, self.t, self.seed = generator, nli, n, temperature, seed
        self.last: dict[str, float] = {}

    def entropy(self, question: str, answers: list[str]) -> float:
        clusters: list[list[str]] = []
        for a in answers:
            for cl in clusters:
                if same_answer(question, a, cl[0], self.nli):
                    cl.append(a)
                    break
            else:
                clusters.append([a])
        p = np.array([len(c) for c in clusters], dtype=float) / len(answers)
        return float(-(p * np.log(p)).sum())

    def score(self, claims: list[Claim]) -> dict[str, float]:
        out = {}
        for c in claims:
            answers = sample_answers(self.gen, c.question, self.n, self.t, self.seed)
            out[c.claim_id] = self.entropy(c.question, answers)
        self.last = out
        return out


class SelfCheckNLI(Baseline):
    """SelfCheckGPT-NLI (Manakul et al., 2023): mean P(contradiction) of the
    claim against each stochastic sample."""

    name = "selfcheck_nli"

    def __init__(self, generator: Backend, nli: NLIModel, n: int = 15, temperature: float = 1.0, seed: int = 42):
        self.gen, self.nli, self.n, self.t, self.seed = generator, nli, n, temperature, seed

    def score(self, claims: list[Claim]) -> dict[str, float]:
        out = {}
        for c in claims:
            samples = sample_answers(self.gen, c.question, self.n, self.t, self.seed, max_new_tokens=128)
            premises = [f"The answer to '{c.question}' is {s}." for s in samples]
            preds = self.nli.predict([(p, c.text) for p in premises])
            out[c.claim_id] = float(np.mean([d["contradiction"] for d in preds]))
        return out


class CrossModelDisagreement(Baseline):
    """Fraction of other models whose greedy answer differs from the generator's."""

    name = "cross_model"

    def __init__(self, others: dict[str, Backend], nli: Optional[NLIModel] = None):
        self.others, self.nli = others, nli

    def score(self, claims: list[Claim]) -> dict[str, float]:
        out = {}
        for c in claims:
            others = [m for name, m in self.others.items() if name != c.generator]
            if not others:
                continue
            dis = [not same_answer(c.question, c.answer, greedy_answer(m, c.question), self.nli) for m in others]
            out[c.claim_id] = float(np.mean(dis))
        return out


class SAC3(Baseline):
    """SAC3 (Zhang et al., 2023): semantically equivalent question perturbation
    (cross-question) plus a second model (cross-model). Score = fraction of
    (paraphrase, model) answers inconsistent with the original answer."""

    name = "sac3"

    def __init__(self, generator_backends: dict[str, Backend], verifier: Backend, helper: Optional[Backend],
                 nli: Optional[NLIModel] = None, n_paraphrases: int = 4, samples_per_q: int = 1):
        self.gens, self.verifier, self.nli = generator_backends, verifier, nli
        self.builder = ClaimBuilder(helper, n_paraphrases=n_paraphrases)
        self.k = samples_per_q

    def score(self, claims: list[Claim]) -> dict[str, float]:
        out = {}
        for c in claims:
            gen = self.gens[c.generator]
            paras = c.meta.get("paraphrases") or (
                self.builder._paraphrases(c.question) if self.builder.helper is not None else []
            )
            questions = [c.question] + list(paras)
            answers = []
            for q in questions:
                answers += sample_answers(gen, q, self.k, temperature=1.0 if self.k > 1 else 0.0)
                answers.append(greedy_answer(self.verifier, q))
            out[c.claim_id] = float(np.mean([not same_answer(c.question, c.answer, a, self.nli) for a in answers]))
        return out


class VerifyWhenUncertain(Baseline):
    """Verify-when-Uncertain (Xue et al., 2025): self-consistency first; only
    when it falls in an uncertain band [lo, hi] call a verifier model and
    average the two signals."""

    name = "verify_when_uncertain"

    def __init__(self, generator_backends: dict[str, Backend], verifier: Backend, nli: Optional[NLIModel] = None,
                 n: int = 10, lo: float = 0.2, hi: float = 0.8, seed: int = 42):
        self.gens, self.verifier, self.nli = generator_backends, verifier, nli
        self.n, self.lo, self.hi, self.seed = n, lo, hi, seed

    def score(self, claims: list[Claim]) -> dict[str, float]:
        out = {}
        for c in claims:
            samples = sample_answers(self.gens[c.generator], c.question, self.n, 1.0, self.seed)
            sc = float(np.mean([not same_answer(c.question, c.answer, s, self.nli) for s in samples]))
            if self.lo <= sc <= self.hi:
                vs = sample_answers(self.verifier, c.question, max(3, self.n // 2), 1.0, self.seed)
                cm = float(np.mean([not same_answer(c.question, c.answer, s, self.nli) for s in vs]))
                sc = 0.5 * (sc + cm)
            out[c.claim_id] = sc
        return out


def entropy_from_counts(counts: list[int]) -> float:
    n = sum(counts)
    return -sum((k / n) * math.log(k / n) for k in counts if k)
