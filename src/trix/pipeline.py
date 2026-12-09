"""End-to-end TRIX detector (report Fig. 1).

    question -> target LLM answer -> atomic claims
             -> TRIX-L (prompt families x scorer models, forced decoding, robust fit)
             -> RAMP   (typed mutations, NLI check, verifiers x polarities, anchor calibration)
             -> fusion + conformal threshold -> flag / accept + reason

Collection (model calls) and scoring (pure numpy) are separate so a run can
be collected once and re-scored under every ablation.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from tqdm import tqdm

from trix.backends.base import Backend, ForcedRequest, GenRequest, YesNoRequest, normalise_yes
from trix.config import TrixConfig
from trix.families import FamilyBuilder, REASONING
from trix.fusion import LogisticFusion, ReasonAssigner, build_features
from trix.ramp.calibration import Calibration, Likelihood, UncalibratedLikelihood
from trix.ramp.inference import RampInference, RampResult
from trix.ramp.mutate import LLMMutator, Mutator, generate_mutations
from trix.ramp.validate import MutationValidator, NoValidation, Validator
from trix.ramp.verify import Verifier
from trix.trix_l.decompose import EffectsModel, InteractionDecomposer
from trix.trix_l.scores import TrixLScore, score_all
from trix.types import Cell, Claim, Mutation, Prompt, VerifyObs
from trix.utils import logit, read_json, write_json


@dataclass
class Detection:
    claim_id: str
    score: float
    flagged: Optional[bool]
    reason: str
    explanation: str
    trixl: Optional[dict] = None
    ramp: Optional[dict] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class InstrumentScores:
    trixl: dict[str, TrixLScore] = field(default_factory=dict)
    ramp: dict[str, RampResult] = field(default_factory=dict)


class TrixDetector:
    def __init__(
        self,
        cfg: TrixConfig,
        backends: dict[str, Backend],
        mutator: Optional[Mutator] = None,
        validator: Optional[Validator] = None,
        likelihood: Optional[Likelihood] = None,
    ):
        self.cfg = cfg
        self.backends = backends
        self.families = FamilyBuilder(cfg.trixl)
        self.decomposer = InteractionDecomposer(
            method=cfg.trixl.method,
            use_delta=cfg.trixl.use_delta,
            standardize=cfg.trixl.standardize,
            max_iter=cfg.trixl.max_iter,
            tol=cfg.trixl.tol,
        )
        self.mutator = mutator
        if self.mutator is None and cfg.helper and cfg.helper in backends:
            self.mutator = LLMMutator(backends[cfg.helper], temperature=cfg.ramp.mutation_temperature,
                                      seed=cfg.seeds[0] if cfg.seeds else 42)
        self.validator = validator
        self.likelihood: Likelihood = likelihood or UncalibratedLikelihood(cfg.ramp.uncalibrated_strength, cfg.ramp.y_eps)
        self.effects: Optional[EffectsModel] = None
        self.fusion: Optional[LogisticFusion] = None
        self.threshold: Optional[float] = None
        self.reasons = ReasonAssigner(cfg.reasons)

    # ------------------------------------------------------------------ #
    # Roles
    # ------------------------------------------------------------------ #
    @property
    def scorers(self) -> dict[str, Backend]:
        return {n: self.backends[n] for n in self.cfg.scorers if n in self.backends and self.backends[n].supports_forced}

    @property
    def verifiers(self) -> dict[str, Backend]:
        names = list(dict.fromkeys(self.cfg.verifiers + ([self.cfg.generator] if self.cfg.generator else [])))
        return {n: self.backends[n] for n in names if n in self.backends}

    def _get_validator(self) -> Validator:
        if self.validator is not None:
            return self.validator
        if not self.cfg.ramp.nli_enabled:
            self.validator = NoValidation()
        else:
            from trix.nli import HFNLI

            self.validator = MutationValidator(HFNLI(self.cfg.ramp.nli_model), threshold=self.cfg.ramp.nli_threshold)
        return self.validator

    # ------------------------------------------------------------------ #
    # Collection (model calls)
    # ------------------------------------------------------------------ #
    def make_mutations(self, claims: list[Claim], progress: bool = True) -> list[Mutation]:
        if self.mutator is None:
            raise ValueError("no mutator: set cfg.helper or pass mutator=")
        validator = self._get_validator()
        out: list[Mutation] = []
        for c in tqdm(claims, desc="mutate+validate", disable=not progress):
            muts = generate_mutations(c, self.mutator, self.cfg.ramp.relations, self.cfg.ramp.per_type,
                                      include_base=self.cfg.ramp.include_base)
            out.extend(validator.validate(c.text, muts))
        return out

    def build_prompts(self, claim: Claim, mutations: list[Mutation]) -> list[Prompt]:
        return self.families.build(claim, mutations)

    def collect_cells(self, claims: list[Claim], mutations: list[Mutation], progress: bool = True) -> list[Cell]:
        by_claim: dict[str, list[Mutation]] = defaultdict(list)
        for m in mutations:
            by_claim[m.claim_id].append(m)
        plan = [(c, p) for c in claims for p in self.build_prompts(c, by_claim.get(c.claim_id, []))]
        cells: list[Cell] = []
        for name, backend in tqdm(self.scorers.items(), desc="TRIX-L scorers", disable=not progress):
            forced = [(c, p) for c, p in plan if p.mode == "forced"]
            verify = [(c, p) for c, p in plan if p.mode == "verify"]
            if self.cfg.trixl.reasoning_generate:
                forced = self._with_reasoning(backend, forced)
            reqs = [
                ForcedRequest(p.text, p.target, {"kind": "trixl_forced", "claim_id": c.claim_id, "family": p.family,
                                                 "prompt_id": p.prompt_id, **p.meta})
                for c, p in forced
            ]
            for (c, p), ts in zip(forced, backend.forced(reqs) if reqs else []):
                support = ts.first if self.cfg.trixl.entity_first_token else ts.mean
                cells.append(Cell(c.claim_id, p.prompt_id, p.family, name, float(support), ts.tokens, ts.logprobs))
            yreqs = [
                YesNoRequest(p.text, {"kind": "trixl_verify", "claim_id": c.claim_id, "family": p.family,
                                      "prompt_id": p.prompt_id, "relation": p.relation, "polarity": "pos", **p.meta})
                for c, p in verify
            ]
            for (c, p), (py, pn) in zip(verify, backend.yes_no(yreqs) if yreqs else []):
                y = normalise_yes(py, pn)
                support = float(logit(y if p.support_on == "yes" else 1.0 - y, eps=self.cfg.ramp.y_eps))
                cells.append(Cell(c.claim_id, p.prompt_id, p.family, name, support))
        return cells

    def _with_reasoning(self, backend: Backend, forced: list[tuple[Claim, Prompt]]) -> list[tuple[Claim, Prompt]]:
        """Optionally let each scorer write its own reasoning chain, then force
        the final answer after it (chain is generated greedily, once)."""
        out = []
        for c, p in forced:
            if p.family != REASONING:
                out.append((c, p))
                continue
            chain = backend.generate([GenRequest(p.text, temperature=0.0, max_new_tokens=256,
                                                 tags={"claim_id": c.claim_id, "kind": "reasoning"})])[0][0]
            chain = chain.split("Final answer")[0].strip()
            q = Prompt(**{**asdict(p), "text": f"{p.text}\n\nReasoning: {chain}\n\nNow state only the final answer."})
            out.append((c, q))
        return out

    def collect_obs(self, mutations: list[Mutation], progress: bool = True) -> list[VerifyObs]:
        verifier = Verifier(self.verifiers, self.cfg.ramp.polarities)
        by_claim: dict[str, list[Mutation]] = defaultdict(list)
        for m in mutations:
            by_claim[m.claim_id].append(m)
        obs: list[VerifyObs] = []
        for _, muts in tqdm(by_claim.items(), desc="RAMP verify", disable=not progress):
            obs.extend(verifier.verify(muts))
        return obs

    # ------------------------------------------------------------------ #
    # Scoring (no model calls)
    # ------------------------------------------------------------------ #
    def fit_effects(self, cells: list[Cell]) -> EffectsModel:
        fams = set(self.cfg.trixl.families)
        self.effects = self.decomposer.fit([c for c in cells if c.family in fams])
        return self.effects

    def set_calibration(self, calibration: Optional[Calibration]) -> None:
        if calibration is not None and self.cfg.ramp.calibrate:
            self.likelihood = calibration
        else:
            self.likelihood = UncalibratedLikelihood(self.cfg.ramp.uncalibrated_strength, self.cfg.ramp.y_eps)

    def ramp_inference(self) -> RampInference:
        r = self.cfg.ramp
        return RampInference(
            self.likelihood,
            prior_false=r.prior_false,
            rho=r.rho,
            rho_ent=r.rho_ent,
            relation_noise=r.relation_noise,
            con_as_neg=r.con_as_neg,
            polarities=r.polarities,
            models=list(self.verifiers) or None,
        )

    def instrument_scores(self, claims: list[Claim], cells: list[Cell], obs: list[VerifyObs],
                          valid_mutations: Optional[set[str]] = None) -> InstrumentScores:
        """``valid_mutations``: ids of mutations that passed validation; RAMP
        observations on other mutations are ignored (None = use all)."""
        gens = {c.claim_id: c.generator for c in claims}
        ids = set(gens)
        if valid_mutations is not None:
            obs = [o for o in obs if o.mutation_id in valid_mutations]
        out = InstrumentScores()
        fams = set(self.cfg.trixl.families)
        use_cells = [c for c in cells if c.claim_id in ids and c.family in fams]
        if use_cells:
            if self.effects is None:
                self.fit_effects(use_cells)
            residuals = self.decomposer.transform(self.effects, use_cells)  # type: ignore[arg-type]
            out.trixl = score_all(residuals, self.effects, gens)  # type: ignore[arg-type]
        use_obs = [o for o in obs if o.claim_id in ids]
        if use_obs:
            inf = self.ramp_inference()
            if self.cfg.ramp.self_only:
                use_obs = [o for o in use_obs if o.model == gens.get(o.claim_id)]
                inf.models = None
            out.ramp = inf.infer_all(use_obs, gens)
        return out

    def features(self, claim_ids: list[str], scores: InstrumentScores) -> np.ndarray:
        return build_features(claim_ids, scores.trixl, scores.ramp, self.cfg.fusion.features)

    def fit_fusion(self, claim_ids: list[str], labels: list[int], scores: InstrumentScores, seed: int = 42) -> LogisticFusion:
        X = self.features(claim_ids, scores)
        self.fusion = LogisticFusion(l2=self.cfg.fusion.l2, seed=seed, feature_names=list(self.cfg.fusion.features))
        self.fusion.fit(X, np.asarray(labels))
        if scores.ramp:
            self.reasons.fit(scores.ramp)
        return self.fusion

    def fused_scores(self, claim_ids: list[str], scores: InstrumentScores) -> np.ndarray:
        if self.fusion is None:
            raise RuntimeError("fit_fusion first")
        return self.fusion.predict_proba(self.features(claim_ids, scores))

    def calibrate_threshold(self, fused: np.ndarray, labels: np.ndarray, alpha: float) -> float:
        from trix.conformal import calibrate

        self.threshold = calibrate(fused, labels, alpha, self.cfg.conformal.mode, self.cfg.conformal.delta)
        return self.threshold

    def detect(self, claims: list[Claim], cells: list[Cell], obs: list[VerifyObs],
               valid_mutations: Optional[set[str]] = None) -> list[Detection]:
        scores = self.instrument_scores(claims, cells, obs, valid_mutations)
        ids = [c.claim_id for c in claims]
        fused = self.fused_scores(ids, scores)
        dets = []
        for cid, s in zip(ids, fused):
            t, r = scores.trixl.get(cid), scores.ramp.get(cid)
            flagged = None if self.threshold is None else bool(s >= self.threshold)
            dets.append(
                Detection(
                    claim_id=cid,
                    score=float(s),
                    flagged=flagged,
                    reason=self.reasons.reason(t, r),
                    explanation=self.reasons.explain(t, r),
                    trixl=t.to_dict() if t else None,
                    ramp=r.to_dict() if r else None,
                )
            )
        return dets

    # ------------------------------------------------------------------ #
    # One-shot use on new claims (after fitting / loading)
    # ------------------------------------------------------------------ #
    def run(self, claims: list[Claim], progress: bool = True) -> list[Detection]:
        muts = self.make_mutations(claims, progress)
        cells = self.collect_cells(claims, muts, progress)
        obs = self.collect_obs(muts, progress)
        return self.detect(claims, cells, obs, {m.mutation_id for m in muts if m.valid is not False})

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        if self.effects is not None:
            write_json(d / "effects.json", self.effects.to_dict())
        if isinstance(self.likelihood, Calibration):
            self.likelihood.save(d / "calibration.json")
        if self.fusion is not None:
            write_json(d / "fusion.json", self.fusion.to_dict())
        write_json(d / "detector.json", {
            "threshold": None if self.threshold is None or not math.isfinite(self.threshold) else self.threshold,
            "reasons": {"inc_low": self.reasons.inc_low, "inc_high": self.reasons.inc_high},
            "config": self.cfg.to_dict(),
        })

    def load(self, directory: str | Path) -> "TrixDetector":
        d = Path(directory)
        if (d / "effects.json").exists():
            self.effects = EffectsModel.from_dict(read_json(d / "effects.json"))
        if (d / "calibration.json").exists():
            self.set_calibration(Calibration.load(d / "calibration.json"))
        if (d / "fusion.json").exists():
            self.fusion = LogisticFusion.from_dict(read_json(d / "fusion.json"))
        if (d / "detector.json").exists():
            meta = read_json(d / "detector.json")
            self.threshold = meta.get("threshold")
            self.reasons.inc_low = meta["reasons"]["inc_low"]
            self.reasons.inc_high = meta["reasons"]["inc_high"]
        return self
