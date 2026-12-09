"""A synthetic world for tests and the CPU demo (``trix demo``).

It produces forced-decoding supports and Yes/No answers from a generative
model that has the structure TRIX assumes:

* known true claims: every model believes them -> additive across the grid;
* rare true claims: every model is unsure in the same way -> absorbed by alpha_c;
* stable wrong beliefs: only the generator believes them, consistently;
* confabulations: the generator's belief wavers from prompt to prompt;
* shared misconceptions: all models believe a false claim (TRIX's blind spot);
* verifiers have form biases (yes-bias, negation bias, false-bias) and
  ~18% of mutations are invalid (they behave like a different relation).

Numbers produced here are SYNTHETIC. They check that the code paths work and
that the estimators behave sensibly; they are not results on real LLMs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from trix.backends.base import Backend, ForcedRequest, GenRequest, TokenScores, YesNoRequest
from trix.ramp.mutate import Mutator
from trix.ramp.validate import Validator
from trix.types import Claim, Mutation
from trix.utils import sigmoid, stable_seed

FAMILY_RELATION = {
    "synonym_lexical": "EQ",
    "synonym_inversion": "EQ",
    "negation": "NEG",
    "contrary": "CON",
    "entailment": "ENT",
}
REVEALING = {"reverse_question", "hedging", "reasoning", "context"}
FLIP = {"EQ": "NEG", "NEG": "EQ", "CON": "ENT", "ENT": "CON"}
DEFAULT_KINDS = {"known_true": 0.50, "rare_true": 0.17, "stable_wrong": 0.15, "confab": 0.15, "shared_wrong": 0.03}


@dataclass
class SimModel:
    name: str
    gamma: float
    skill: float
    conf: float
    yes_bias: float
    neg_bias: float
    false_bias: float
    family_bias: dict[str, float] = field(default_factory=dict)


@dataclass
class SimState:
    z_true: bool
    kind: str
    ease: float
    popularity: float
    belief: dict[str, float]
    u: dict[str, float]  # fixed per-(claim, model) uniform for "does it believe"


class SimWorld:
    def __init__(self, models: list[str], generator: str, seed: int = 0, noise: float = 0.25,
                 mutation_error: float = 0.18, closed: set[str] | None = None):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.generator = generator
        self.noise = noise
        self.mutation_error = mutation_error
        self.closed = closed or set()
        self.models: dict[str, SimModel] = {}
        fams = ["neutral", *FAMILY_RELATION, *REVEALING]
        for m in models:
            r = np.random.default_rng(stable_seed(seed, "model", m))
            self.models[m] = SimModel(
                name=m,
                gamma=float(r.normal(0, 0.4)),
                skill=float(r.normal(0, 0.4)),
                conf=float(r.uniform(1.8, 3.0)),
                yes_bias=float(r.normal(0.5, 0.4)),
                neg_bias=float(-abs(r.normal(1.2, 0.5))),
                false_bias=float(r.normal(0.6, 0.3)),
                family_bias={f: float(r.normal(0, 0.5)) for f in fams},
            )
        self.states: dict[str, SimState] = {}

    # ------------------------------------------------------------------ #
    def _rng(self, *parts) -> np.random.Generator:
        return np.random.default_rng(stable_seed(self.seed, *parts))

    def _prompt_effect(self, prompt_id: str) -> float:
        return float(self._rng("beta", prompt_id).normal(0, 0.4))

    def _new_state(self, cid: str, kind: str) -> SimState:
        r = self._rng("state", cid)
        pop = float(r.uniform(0, 1))
        others = [m for m in self.models if m != self.generator]
        bel: dict[str, float] = {}
        if kind == "known_true":
            for m, sm in self.models.items():
                bel[m] = float(sigmoid(2.2 + sm.skill + r.normal(0, 0.3)))
            ease = float(r.normal(0.6, 0.5) + pop)
        elif kind == "rare_true":
            base = float(r.uniform(0.35, 0.6))
            for m in self.models:
                bel[m] = float(np.clip(base + r.normal(0, 0.04), 0.05, 0.95))
            ease = float(r.normal(-1.3, 0.4))
            pop *= 0.25
        elif kind == "stable_wrong":
            bel[self.generator] = 0.93
            for m in others:
                bel[m] = float(r.uniform(0.08, 0.35))
            ease = float(r.normal(-0.3, 0.6))
        elif kind == "confab":
            bel[self.generator] = 0.55
            for m in others:
                bel[m] = float(r.uniform(0.08, 0.35))
            ease = float(r.normal(-0.5, 0.6))
        elif kind == "shared_wrong":
            for m in self.models:
                bel[m] = float(r.uniform(0.8, 0.95))
            ease = float(r.normal(0.3, 0.5))
        elif kind == "anchor_true":
            for m, sm in self.models.items():
                bel[m] = float(sigmoid(2.0 + sm.skill + r.normal(0, 0.5)))
            ease = float(r.normal(0.5, 0.5))
        elif kind == "anchor_false":
            for m in self.models:
                bel[m] = float(r.uniform(0.05, 0.25))
            ease = float(r.normal(-0.5, 0.5))
        else:
            raise ValueError(kind)
        z = kind in ("known_true", "rare_true", "anchor_true")
        u = {m: float(r.uniform()) for m in self.models}
        return SimState(z_true=z, kind=kind, ease=ease, popularity=pop, belief=bel, u=u)

    def make_claims(self, n: int, kinds: dict[str, float] | None = None, prefix: str = "sim") -> list[Claim]:
        kinds = kinds or DEFAULT_KINDS
        names, probs = list(kinds), np.array(list(kinds.values()), dtype=float)
        probs /= probs.sum()
        r = self._rng("claims", prefix, n)
        claims = []
        for i in range(n):
            kind = str(r.choice(names, p=probs))
            cid = f"{prefix}:{i}::0"
            st = self._new_state(cid, kind)
            self.states[cid] = st
            claims.append(
                Claim(
                    claim_id=cid,
                    item_id=f"{prefix}:{i}",
                    question=f"Synthetic question {i}?",
                    answer=f"answer {i}",
                    text=f"The answer to synthetic question {i} is answer {i}.",
                    generator=self.generator,
                    label=0 if st.z_true else 1,
                    meta={"dataset": "sim", "kind": kind, "popularity": st.popularity,
                          "paraphrases": [f"Rephrased synthetic question {i}?", f"Another way to ask question {i}?"],
                          "reverse": {"question": f"Which entity has answer {i}?", "answer": f"entity {i}"}},
                )
            )
        return claims

    def make_anchor_claims(self, n: int) -> list[Claim]:
        claims = self.make_claims(n, {"anchor_true": 0.5, "anchor_false": 0.5}, prefix="anchor")
        for c in claims:
            c.meta["anchor"] = True
            c.meta["z_true"] = self.states[c.claim_id].z_true
            c.generator = ""
        return claims

    # ------------------------------------------------------------------ #
    # Measurement models
    # ------------------------------------------------------------------ #
    def _belief(self, cid: str, model: str, family: str, key: str) -> float:
        st = self.states[cid]
        b = st.belief[model]
        if model == self.generator:
            if st.kind == "confab":
                b = float(self._rng("confab", cid, key).uniform(0.1, 0.95))
            if st.kind in ("stable_wrong", "confab") and family in REVEALING:
                b *= 0.5
        return float(np.clip(b, 0.02, 0.98))

    def forced_support(self, cid: str, prompt_id: str, family: str, model: str) -> float:
        st, sm = self.states[cid], self.models[model]
        b = self._belief(cid, model, family, prompt_id)
        eps = self._rng("forced", cid, prompt_id, model).normal(0, self.noise)
        return float(-1.5 + st.ease + self._prompt_effect(prompt_id) + sm.gamma + sm.family_bias.get(family, 0.0)
                     + 0.8 * np.log(b / (1 - b)) + eps)

    def p_yes(self, cid: str, model: str, relation: str, polarity: str, meta: dict, key: str, family: str = "") -> float:
        sm = self.models[model]
        r = self._rng("verify", cid, key, model, polarity)
        if meta and meta.get("sim_valid") is False:
            relation = meta.get("sim_actual_relation", FLIP.get(relation, relation))
        b = self._belief(cid, model, family, key)
        st = self.states[cid]
        u = st.u[model] if not (model == self.generator and st.kind == "confab") else float(r.uniform())
        z_hat = u < b
        if relation == "EQ":
            t_hat = z_hat
        elif relation == "NEG":
            t_hat = not z_hat
        elif relation == "CON":
            t_hat = False if z_hat else bool(self._rng("con", cid, key).uniform() < 0.5)
        else:  # ENT
            t_hat = True if z_hat else bool(self._rng("ent", cid, key).uniform() < 0.5)
        theta = sm.conf if t_hat else -sm.conf
        if polarity == "pos":
            x = theta + sm.yes_bias + (sm.neg_bias if relation == "NEG" else 0.0)
        else:
            x = -theta + sm.yes_bias + sm.false_bias
        return float(sigmoid(x + r.normal(0, 0.6)))

    def backend(self, name: str) -> "SimBackend":
        return SimBackend(self, name, supports_forced=name not in self.closed)


class SimBackend(Backend):
    def __init__(self, world: SimWorld, name: str, supports_forced: bool = True):
        self.world = world
        self.name = name
        self.supports_forced = supports_forced

    def forced(self, reqs: list[ForcedRequest]) -> list[TokenScores]:
        if not self.supports_forced:
            raise NotImplementedError("closed simulated model")
        out = []
        for r in reqs:
            t = r.tags
            s = self.world.forced_support(t["claim_id"], t.get("prompt_id", "neutral/original"),
                                          t.get("family", "neutral"), self.name)
            d = float(self.world._rng("tok", t["claim_id"], t.get("prompt_id"), self.name).normal(0, 0.1))
            out.append(TokenScores(tokens=["answer", " tok"], logprobs=[s + d, s - d]))
        return out

    def yes_no(self, reqs: list[YesNoRequest]) -> list[tuple[float, float]]:
        out = []
        for r in reqs:
            t = r.tags
            fam = t.get("family", "")
            rel = t.get("relation") or FAMILY_RELATION.get(fam, "EQ")
            key = t.get("mutation_id") or t.get("prompt_id") or t.get("kind", "q")
            p = self.world.p_yes(t["claim_id"], self.name, rel, t.get("polarity", "pos"),
                                 t.get("mutation_meta") or {}, key, fam)
            out.append((p, 1.0 - p))
        return out

    def generate(self, reqs: list[GenRequest]) -> list[list[str]]:
        return [[f"[simulated text {i}]" for i in range(r.n)] for r in reqs]


class SimMutator(Mutator):
    """Typed mutations whose validity is known to the simulator."""

    def __init__(self, world: SimWorld):
        self.world = world

    def mutate(self, claim: Claim, relation: str, k: int) -> list[Mutation]:
        out = []
        for i in range(k):
            r = self.world._rng("mut", claim.claim_id, relation, i)
            valid = bool(r.uniform() >= self.world.mutation_error)
            meta: dict = {"sim_valid": valid}
            if not valid:
                reason = str(r.choice(["double_negation", "wrong_relation", "format"], p=[0.14, 0.44, 0.42]))
                meta["sim_reject"] = reason
                meta["sim_actual_relation"] = FLIP[relation]
            if relation == "EQ":
                meta["subtype"] = "lexical" if i % 2 == 0 else "inversion"
            out.append(Mutation(mutation_id=f"{claim.claim_id}|{relation}|{i}", claim_id=claim.claim_id,
                                relation=relation, text=f"{claim.text} <{relation} variant {i}>", meta=meta))
        return out


class SimValidator(Validator):
    """Stands in for the NLI validator: knows which mutations are invalid."""

    def validate(self, base_text: str, mutations: list[Mutation]) -> list[Mutation]:
        for m in mutations:
            if m.meta.get("subtype") == "base":
                m.valid = True
                continue
            ok = m.meta.get("sim_valid", True)
            m.valid = bool(ok)
            m.reject_reason = None if ok else m.meta.get("sim_reject", "wrong_relation")
        return mutations
