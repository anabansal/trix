"""vLLM backend: batched forced decoding via ``prompt_logprobs`` (used for the
full runs on 4x A100). Same interface as :class:`trix.backends.hf.HFBackend`."""

from __future__ import annotations

import math
from typing import Any

from trix.backends.base import (
    NO_STRINGS,
    YES_STRINGS,
    Backend,
    ForcedRequest,
    GenRequest,
    TokenScores,
    YesNoRequest,
    with_yes_no,
)


class VLLMBackend(Backend):
    supports_forced = True

    def __init__(
        self,
        name: str,
        model_id: str,
        dtype: str = "bfloat16",
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 4096,
        yes_no_top_k: int = 20,
        **_: Any,
    ):
        from vllm import LLM

        self.name = name
        self.model_id = model_id
        self.llm = LLM(
            model=model_id,
            dtype=dtype,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
        )
        self.tok = self.llm.get_tokenizer()
        self.max_model_len = max_model_len
        self.top_k = yes_no_top_k
        self._yes_ids = {self.tok.encode(s, add_special_tokens=False)[0] for s in YES_STRINGS}
        self._no_ids = {self.tok.encode(s, add_special_tokens=False)[0] for s in NO_STRINGS}

    def chat(self, prompt: str) -> str:
        if getattr(self.tok, "chat_template", None):
            return self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        return f"{prompt}\n"

    def _prefix_ids(self, prompt: str) -> list[int]:
        has_template = getattr(self.tok, "chat_template", None) is not None
        return self.tok.encode(self.chat(prompt), add_special_tokens=not has_template)

    def forced(self, reqs: list[ForcedRequest]) -> list[TokenScores]:
        from vllm import SamplingParams

        prompts, spans = [], []
        for r in reqs:
            pre = self._prefix_ids(r.prompt)
            cont = self.tok.encode(r.continuation, add_special_tokens=False)
            ids = (pre + cont)[-(self.max_model_len - 1) :]
            n_cont = min(len(cont), len(ids) - 1)
            prompts.append({"prompt_token_ids": ids})
            spans.append((len(ids) - n_cont, len(ids)))
        params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        result = []
        for out, (start, end), p in zip(outputs, spans, prompts):
            ids = p["prompt_token_ids"]
            lps, toks = [], []
            for pos in range(start, end):
                entry = out.prompt_logprobs[pos] or {}
                lp = entry.get(ids[pos])
                lps.append(lp.logprob if lp is not None else -math.inf)
                toks.append(self.tok.decode([ids[pos]]))
            result.append(TokenScores(tokens=toks, logprobs=lps))
        return result

    def yes_no(self, reqs: list[YesNoRequest]) -> list[tuple[float, float]]:
        from vllm import SamplingParams

        prompts = [{"prompt_token_ids": self._prefix_ids(with_yes_no(r.prompt))} for r in reqs]
        params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=self.top_k)
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        res = []
        for out in outputs:
            top = out.outputs[0].logprobs[0] if out.outputs[0].logprobs else {}
            p_yes = sum(math.exp(v.logprob) for k, v in top.items() if k in self._yes_ids)
            p_no = sum(math.exp(v.logprob) for k, v in top.items() if k in self._no_ids)
            res.append((p_yes, p_no))
        return res

    def generate(self, reqs: list[GenRequest]) -> list[list[str]]:
        from vllm import SamplingParams

        res = []
        for r in reqs:
            params = SamplingParams(
                n=r.n,
                temperature=r.temperature,
                max_tokens=r.max_new_tokens,
                seed=r.seed,
            )
            out = self.llm.generate([self.chat(r.prompt)], params, use_tqdm=False)[0]
            res.append([o.text.strip() for o in out.outputs])
        return res
