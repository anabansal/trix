"""HuggingFace Transformers backend (open-weight scorer / verifier / generator).

Forced decoding: the chat-formatted prompt and the continuation are tokenised
separately and concatenated, so continuation token boundaries are exact; the
log-probability of each continuation token is read from the previous position.
"""

from __future__ import annotations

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
from trix.utils import batched


class HFBackend(Backend):
    supports_forced = True

    def __init__(
        self,
        name: str,
        model_id: str,
        dtype: str = "bfloat16",
        device_map: str | dict = "auto",
        batch_size: int = 8,
        max_length: int = 4096,
        use_chat_template: bool = True,
        trust_remote_code: bool = False,
        **_: Any,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        self.model_id = model_id
        self.batch_size = batch_size
        self.max_length = max_length
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=getattr(torch, dtype),
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )
        self.model.eval()
        self.use_chat_template = use_chat_template and getattr(self.tok, "chat_template", None) is not None
        self._yes_ids = self._first_token_ids(YES_STRINGS)
        self._no_ids = self._first_token_ids(NO_STRINGS)

    # ------------------------------------------------------------------ #
    def _first_token_ids(self, strings: list[str]) -> list[int]:
        ids = set()
        for s in strings:
            enc = self.tok(s, add_special_tokens=False)["input_ids"]
            if enc:
                ids.add(enc[0])
        return sorted(ids)

    def chat(self, prompt: str) -> str:
        """Format a user turn and open the assistant turn (system text is
        folded into the user turn because some templates, e.g. Gemma, reject
        a system role)."""
        if self.use_chat_template:
            return self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        return f"{prompt}\n"

    def _encode_prefix(self, text: str) -> list[int]:
        # Chat templates already contain BOS; plain prompts need it added.
        return self.tok(text, add_special_tokens=not self.use_chat_template)["input_ids"]

    @property
    def device(self):
        return next(self.model.parameters()).device

    # ------------------------------------------------------------------ #
    def forced(self, reqs: list[ForcedRequest]) -> list[TokenScores]:
        torch = self.torch
        out: list[TokenScores] = []
        for batch in batched(reqs, self.batch_size):
            seqs, spans = [], []
            for r in batch:
                pre = self._encode_prefix(self.chat(r.prompt))
                cont = self.tok(r.continuation, add_special_tokens=False)["input_ids"]
                ids = (pre + cont)[-self.max_length :]
                n_cont = min(len(cont), len(ids) - 1)
                seqs.append(ids)
                spans.append((len(ids) - n_cont, len(ids), cont[-n_cont:] if n_cont else []))
            width = max(len(s) for s in seqs)
            pad = self.tok.pad_token_id
            input_ids = torch.full((len(seqs), width), pad, dtype=torch.long)
            attn = torch.zeros((len(seqs), width), dtype=torch.long)
            for i, s in enumerate(seqs):  # right padding keeps positions aligned
                input_ids[i, : len(s)] = torch.tensor(s)
                attn[i, : len(s)] = 1
            with torch.no_grad():
                logits = self.model(
                    input_ids=input_ids.to(self.device), attention_mask=attn.to(self.device)
                ).logits.float()
            logp = torch.log_softmax(logits, dim=-1)
            for i, (start, end, cont_ids) in enumerate(spans):
                lps = [float(logp[i, pos - 1, seqs[i][pos]]) for pos in range(start, end)]
                toks = [self.tok.decode([t]) for t in cont_ids]
                out.append(TokenScores(tokens=toks, logprobs=lps))
        return out

    def yes_no(self, reqs: list[YesNoRequest]) -> list[tuple[float, float]]:
        torch = self.torch
        out: list[tuple[float, float]] = []
        for batch in batched(reqs, self.batch_size):
            seqs = [self._encode_prefix(self.chat(with_yes_no(r.prompt)))[-self.max_length :] for r in batch]
            width = max(len(s) for s in seqs)
            pad = self.tok.pad_token_id
            input_ids = torch.full((len(seqs), width), pad, dtype=torch.long)
            attn = torch.zeros((len(seqs), width), dtype=torch.long)
            for i, s in enumerate(seqs):  # left padding: last position is the next token
                input_ids[i, width - len(s) :] = torch.tensor(s)
                attn[i, width - len(s) :] = 1
            with torch.no_grad():
                logits = self.model(
                    input_ids=input_ids.to(self.device), attention_mask=attn.to(self.device)
                ).logits[:, -1, :].float()
            probs = torch.softmax(logits, dim=-1)
            for i in range(len(seqs)):
                p_yes = float(probs[i, self._yes_ids].sum())
                p_no = float(probs[i, self._no_ids].sum())
                out.append((p_yes, p_no))
        return out

    def generate(self, reqs: list[GenRequest]) -> list[list[str]]:
        torch = self.torch
        out: list[list[str]] = []
        for r in reqs:
            if r.seed is not None:
                torch.manual_seed(r.seed)
            ids = self._encode_prefix(self.chat(r.prompt))
            input_ids = torch.tensor([ids], device=self.device)
            do_sample = r.temperature > 0
            with torch.no_grad():
                gen = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=r.max_new_tokens,
                    do_sample=do_sample,
                    temperature=r.temperature if do_sample else None,
                    top_p=1.0 if do_sample else None,
                    num_return_sequences=r.n,
                    pad_token_id=self.tok.pad_token_id,
                )
            texts = [self.tok.decode(g[len(ids) :], skip_special_tokens=True).strip() for g in gen]
            out.append(texts)
        return out
