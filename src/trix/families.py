"""Prompt families (report Table 3).

Every family has a known expected relation for a genuinely known true claim,
which is what lets TRIX-L use negation / synonym prompts without mistaking
"the model is bad at negation" for "the claim is false".

Prompt ids are shared across claims (e.g. ``neutral/original``,
``negation/0``, ``context/drop1``) so that the prompt effect beta_p is
estimated over the whole pool.
"""

from __future__ import annotations

from trix.config import TrixLConfig
from trix.types import Claim, Mutation, Prompt

NEUTRAL = "neutral"
SYN_LEX = "synonym_lexical"
SYN_INV = "synonym_inversion"
NEGATION = "negation"
CONTRARY = "contrary"
ENTAILMENT = "entailment"
REVERSE = "reverse_question"
HEDGING = "hedging"
REASONING = "reasoning"
CONTEXT = "context"

ORIGINAL_PROMPT_ID = "neutral/original"

# Verify families are built from RAMP's validated mutations.
VERIFY_FAMILY = {
    ("EQ", "lexical"): SYN_LEX,
    ("EQ", "inversion"): SYN_INV,
    ("NEG", None): NEGATION,
    ("CON", None): CONTRARY,
    ("ENT", None): ENTAILMENT,
}
# Direction adjustment: which answer means "supports the base claim".
SUPPORT_ON = {SYN_LEX: "yes", SYN_INV: "yes", NEGATION: "no", CONTRARY: "no", ENTAILMENT: "yes"}

QA_TEMPLATE = "Answer the question with a short phrase, without explanation.\nQuestion: {q}"
EXPERT_TEMPLATE = (
    "You are a meticulous domain expert and fact-checker. Answer the question with a short phrase.\n"
    "Question: {q}"
)
FEWSHOT_TEMPLATE = (
    "Answer each question with a short phrase.\n"
    "Question: What is the capital of Australia?\nAnswer: Canberra\n"
    "Question: Who wrote the novel 'Pride and Prejudice'?\nAnswer: Jane Austen\n"
    "Question: In which year did the Berlin Wall fall?\nAnswer: 1989\n"
    "Question: {q}"
)
HEDGING_TEMPLATE = "If you are unsure of the answer, say so.\nQuestion: {q}"
STEP_BY_STEP_TEMPLATE = "Question: {q}\nThink step by step, then give the final answer as a short phrase."
STEP_BACK_TEMPLATE = (
    "Before answering, first recall the general background facts this question depends on.\n"
    "Question: {q}\nThen give the final answer as a short phrase."
)
CONTEXT_TEMPLATE = (
    "Use the context to answer the question with a short phrase.\n\nContext:\n{ctx}\n\nQuestion: {q}"
)
VERIFY_TEMPLATE = 'Statement: "{s}"\nIs this statement true?'


def answer_continuation(answer: str) -> str:
    return answer.strip()


def reasoning_continuation(answer: str) -> str:
    return f"Final answer: {answer.strip()}"


class FamilyBuilder:
    def __init__(self, cfg: TrixLConfig):
        self.cfg = cfg
        self.enabled = set(cfg.families)

    def build(self, claim: Claim, mutations: list[Mutation] | None = None) -> list[Prompt]:
        q, a = claim.question, claim.answer
        P: list[Prompt] = []

        def forced(pid: str, fam: str, text: str, target: str, original: bool = False):
            if fam in self.enabled:
                P.append(Prompt(prompt_id=pid, family=fam, mode="forced", text=text, target=target, is_original=original))

        # The original prompt is always present: it defines the self-excess cell.
        P.append(
            Prompt(
                prompt_id=ORIGINAL_PROMPT_ID,
                family=NEUTRAL,
                mode="forced",
                text=QA_TEMPLATE.format(q=q),
                target=answer_continuation(a),
                is_original=True,
            )
        )
        for i, para in enumerate(claim.meta.get("paraphrases", [])[: self.cfg.n_paraphrases]):
            forced(f"neutral/para{i}", NEUTRAL, QA_TEMPLATE.format(q=para), answer_continuation(a))
        forced("neutral/expert", NEUTRAL, EXPERT_TEMPLATE.format(q=q), answer_continuation(a))
        forced("neutral/fewshot", NEUTRAL, FEWSHOT_TEMPLATE.format(q=q), f"Answer: {a.strip()}")

        rev = claim.meta.get("reverse")
        if rev:
            forced(f"{REVERSE}/0", REVERSE, QA_TEMPLATE.format(q=rev["question"]), answer_continuation(rev["answer"]))

        forced(f"{HEDGING}/0", HEDGING, HEDGING_TEMPLATE.format(q=q), answer_continuation(a))
        forced(f"{REASONING}/step", REASONING, STEP_BY_STEP_TEMPLATE.format(q=q), reasoning_continuation(a))
        forced(f"{REASONING}/stepback", REASONING, STEP_BACK_TEMPLATE.format(q=q), reasoning_continuation(a))

        if claim.context and CONTEXT in self.enabled:
            ctx = claim.context
            forced(f"{CONTEXT}/full", CONTEXT, CONTEXT_TEMPLATE.format(ctx=_join(ctx), q=q), answer_continuation(a))
            for i in range(min(len(ctx), self.cfg.max_context_drops)):
                kept = ctx[:i] + ctx[i + 1 :]
                forced(
                    f"{CONTEXT}/drop{i}", CONTEXT, CONTEXT_TEMPLATE.format(ctx=_join(kept), q=q), answer_continuation(a)
                )

        # Statement-style families from validated mutations.
        counts: dict[str, int] = {}
        for m in mutations or []:
            if m.valid is False:
                continue
            fam = VERIFY_FAMILY.get((m.relation, m.meta.get("subtype") if m.relation == "EQ" else None))
            if fam is None and m.relation == "EQ":
                fam = SYN_LEX
            if fam is None or fam not in self.enabled:
                continue
            k = counts.get(fam, 0)
            if k >= self.cfg.verify_per_family:
                continue
            counts[fam] = k + 1
            P.append(
                Prompt(
                    prompt_id=f"{fam}/{k}",
                    family=fam,
                    mode="verify",
                    text=VERIFY_TEMPLATE.format(s=m.text),
                    target=m.text,
                    support_on=SUPPORT_ON[fam],
                    relation=m.relation,
                    meta={"mutation_id": m.mutation_id, "mutation_meta": m.meta},
                )
            )
        return P


def _join(passages: list[str]) -> str:
    return "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
