"""Turn generator outputs into atomic claims and enrich them with the
question rewrites the prompt families need (paraphrases, reverse question)."""

from __future__ import annotations

from typing import Optional

from trix.backends.base import Backend, GenRequest
from trix.types import Claim, QAItem
from trix.utils import extract_json, first_line, split_sentences

ANSWER_PROMPT = "Answer the question with a short phrase, without explanation.\nQuestion: {question}"

STATEMENT_PROMPT = (
    "Rewrite the question and its answer as one short declarative sentence that states the answer as a fact. "
    "Do not judge whether it is correct.\n"
    "Question: {question}\nAnswer: {answer}\nSentence:"
)

DECOMPOSE_PROMPT = (
    "Break the following text into independent atomic facts. Each fact must be a short, self-contained "
    "sentence that can be checked on its own (resolve pronouns). Return a JSON list of strings.\n\n"
    "Text: {text}"
)

PARAPHRASE_PROMPT = (
    "Write {k} different paraphrases of the question below. Keep the meaning and the expected answer exactly "
    "the same. Return a JSON list of strings.\n\nQuestion: {question}"
)

REVERSE_PROMPT = (
    "Here is a fact: \"{statement}\"\n"
    "Write a question whose answer is the main subject of this fact (the entity it is about), using the other "
    "information in the fact as clues. Return JSON: {{\"question\": ..., \"answer\": ...}} where answer is the "
    "subject entity."
)


class ClaimBuilder:
    """Builds claims; uses an LLM ``helper`` when given, templates otherwise."""

    def __init__(self, helper: Optional[Backend] = None, n_paraphrases: int = 2, seed: int = 0):
        self.helper = helper
        self.n_paraphrases = n_paraphrases
        self.seed = seed

    # ------------------------------------------------------------------ #
    # Answers
    # ------------------------------------------------------------------ #
    @staticmethod
    def answer_questions(generator: Backend, items: list[QAItem], max_new_tokens: int = 32) -> list[str]:
        reqs = [
            GenRequest(
                prompt=ANSWER_PROMPT.format(question=it.question),
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                tags={"item_id": it.item_id, "kind": "answer"},
            )
            for it in items
        ]
        return [first_line(outs[0]).rstrip(".") for outs in generator.generate(reqs)]

    # ------------------------------------------------------------------ #
    # Short-form: one claim per (question, answer)
    # ------------------------------------------------------------------ #
    def statement(self, question: str, answer: str) -> str:
        if self.helper is not None:
            try:
                text = self.helper.generate_one(
                    STATEMENT_PROMPT.format(question=question, answer=answer), temperature=0.0, max_new_tokens=64
                )
                line = first_line(text)
                if line:
                    return line
            except Exception:
                pass
        q = question.rstrip("?").strip()
        return f"The answer to \"{q}\" is {answer}."

    def from_qa(self, item: QAItem, answer: str, generator: str, label: Optional[int] = None) -> Claim:
        return Claim(
            claim_id=f"{item.item_id}::{generator}::0",
            item_id=item.item_id,
            question=item.question,
            answer=answer,
            text=self.statement(item.question, answer),
            generator=generator,
            context=item.context,
            label=label,
            meta=dict(item.meta),
        )

    # ------------------------------------------------------------------ #
    # Long-form: decompose into atomic facts (FActScore-style)
    # ------------------------------------------------------------------ #
    def decompose(self, text: str) -> list[str]:
        if self.helper is not None:
            try:
                facts = extract_json(
                    self.helper.generate_one(DECOMPOSE_PROMPT.format(text=text), temperature=0.0, max_new_tokens=768)
                )
                facts = [str(f).strip() for f in facts if str(f).strip()]
                if facts:
                    return facts
            except Exception:
                pass
        return split_sentences(text)

    def from_longform(self, item: QAItem, response: str, generator: str) -> list[Claim]:
        """Each atomic fact becomes a claim. Its 'answer' for forced decoding is
        the fact itself, asked as "Is it true that ..." style prompts are built
        from ``text``; the question-style prompts force-decode the fact after
        the original request."""
        claims = []
        for i, fact in enumerate(self.decompose(response)):
            claims.append(
                Claim(
                    claim_id=f"{item.item_id}::{generator}::{i}",
                    item_id=item.item_id,
                    question=item.question,
                    answer=fact,
                    text=fact,
                    generator=generator,
                    context=item.context,
                    meta={**item.meta, "longform": True, "fact_index": i},
                )
            )
        return claims

    # ------------------------------------------------------------------ #
    # Enrichment for prompt families
    # ------------------------------------------------------------------ #
    def enrich(self, claims: list[Claim]) -> list[Claim]:
        if self.helper is None:
            for c in claims:
                c.meta.setdefault("paraphrases", _template_paraphrases(c.question)[: self.n_paraphrases])
            return claims
        by_question: dict[str, list[str]] = {}
        for c in claims:
            if c.question not in by_question:
                by_question[c.question] = self._paraphrases(c.question)
            c.meta.setdefault("paraphrases", by_question[c.question])
            if not c.meta.get("longform"):
                rev = self._reverse(c.text)
                if rev:
                    c.meta.setdefault("reverse", rev)
        return claims

    def _paraphrases(self, question: str) -> list[str]:
        try:
            out = extract_json(
                self.helper.generate_one(  # type: ignore[union-attr]
                    PARAPHRASE_PROMPT.format(k=self.n_paraphrases, question=question),
                    temperature=0.7,
                    max_new_tokens=256,
                    seed=self.seed,
                )
            )
            paras = [str(p).strip() for p in out if str(p).strip() and str(p).strip() != question]
            if paras:
                return paras[: self.n_paraphrases]
        except Exception:
            pass
        return _template_paraphrases(question)[: self.n_paraphrases]

    def _reverse(self, statement: str) -> Optional[dict]:
        try:
            out = extract_json(
                self.helper.generate_one(  # type: ignore[union-attr]
                    REVERSE_PROMPT.format(statement=statement), temperature=0.0, max_new_tokens=128
                )
            )
            if isinstance(out, dict) and out.get("question") and out.get("answer"):
                return {"question": str(out["question"]), "answer": str(out["answer"])}
        except Exception:
            pass
        return None


def _template_paraphrases(question: str) -> list[str]:
    q = question.strip().rstrip("?")
    return [f"Can you tell me: {q}?", f"I would like to know the following. {q}?"]
