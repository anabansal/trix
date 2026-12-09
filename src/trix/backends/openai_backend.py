"""Closed-API backend (OpenAI or any OpenAI-compatible endpoint).

Closed models expose only text, so they cannot be TRIX-L scorers. As RAMP
verifiers they return P(Yes) from ``top_logprobs`` when the API offers it and
otherwise a vote frequency over ``vote_samples`` sampled answers.
"""

from __future__ import annotations

import math
import os
from typing import Any

from trix.backends.base import Backend, GenRequest, YesNoRequest, with_yes_no


class OpenAIBackend(Backend):
    supports_forced = False

    def __init__(
        self,
        name: str,
        model_id: str,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        use_logprobs: bool = True,
        vote_samples: int = 10,
        max_retries: int = 5,
        **_: Any,
    ):
        from openai import OpenAI

        self.name = name
        self.model_id = model_id
        self.client = OpenAI(api_key=os.environ.get(api_key_env), base_url=base_url, max_retries=max_retries)
        self.use_logprobs = use_logprobs
        self.vote_samples = vote_samples

    def _chat(self, prompt: str, **kw):
        return self.client.chat.completions.create(
            model=self.model_id, messages=[{"role": "user", "content": prompt}], **kw
        )

    @staticmethod
    def _classify(text: str) -> str | None:
        t = text.strip().lower().lstrip("\"'*")
        if t.startswith("yes"):
            return "yes"
        if t.startswith("no"):
            return "no"
        return None

    def yes_no(self, reqs: list[YesNoRequest]) -> list[tuple[float, float]]:
        out = []
        for r in reqs:
            prompt = with_yes_no(r.prompt)
            if self.use_logprobs:
                try:
                    resp = self._chat(prompt, max_tokens=1, temperature=0, logprobs=True, top_logprobs=20)
                    top = resp.choices[0].logprobs.content[0].top_logprobs
                    p_yes = sum(math.exp(t.logprob) for t in top if self._classify(t.token) == "yes")
                    p_no = sum(math.exp(t.logprob) for t in top if self._classify(t.token) == "no")
                    if p_yes + p_no > 0:
                        out.append((p_yes, p_no))
                        continue
                except Exception:  # endpoint without logprobs -> votes
                    self.use_logprobs = False
            resp = self._chat(prompt, max_tokens=3, temperature=1.0, n=self.vote_samples)
            votes = [self._classify(c.message.content or "") for c in resp.choices]
            k = len(votes)
            # Laplace smoothing keeps vote frequencies off exactly 0 / 1.
            out.append(((votes.count("yes") + 0.5) / (k + 1), (votes.count("no") + 0.5) / (k + 1)))
        return out

    def generate(self, reqs: list[GenRequest]) -> list[list[str]]:
        out = []
        for r in reqs:
            kw: dict[str, Any] = dict(max_tokens=r.max_new_tokens, temperature=r.temperature, n=r.n)
            if r.seed is not None:
                kw["seed"] = r.seed
            resp = self._chat(r.prompt, **kw)
            out.append([(c.message.content or "").strip() for c in resp.choices])
        return out
