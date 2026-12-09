"""Collect a run: generate answers, label them, build claims, and record every
model measurement TRIX and the baselines need. All later phases (evaluation,
ablations, conformal, taxonomy) re-score these files without model calls."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from trix.backends import Backend, build_backends
from trix.baselines import (
    SAC3,
    CrossModelDisagreement,
    LLMJudge,
    MetaQA,
    PTrue,
    SelfCheckNLI,
    SemanticEntropy,
    VerifyWhenUncertain,
    token_logprob_from_cells,
)
from trix.claims import ClaimBuilder
from trix.config import TrixConfig
from trix.data import Labeler, load
from trix.experiments.io import RunData
from trix.nli import NLIModel
from trix.pipeline import TrixDetector
from trix.ramp.validate import MutationValidator, NoValidation
from trix.types import Claim

log = logging.getLogger(__name__)

ALL_BASELINES = [
    "token_logprob", "p_true", "llm_judge", "semantic_entropy", "selfcheck_nli", "cross_model", "sac3",
    "verify_when_uncertain", "metaqa",
]


def _nli(cfg: TrixConfig) -> Optional[NLIModel]:
    if not cfg.ramp.nli_enabled:
        return None
    from trix.nli import HFNLI

    return HFNLI(cfg.ramp.nli_model)


def run_baselines(names: list[str], cfg: TrixConfig, backends: dict[str, Backend], nli: Optional[NLIModel],
                  claims: list[Claim], cells, seed: int = 42) -> dict[str, dict[str, float]]:
    gen = backends[cfg.generator]
    others = {n: b for n, b in backends.items() if n != cfg.generator and n in set(cfg.scorers) | set(cfg.verifiers)}
    second = next(iter(others.values()), None)
    helper = backends.get(cfg.helper) if cfg.helper else None
    gens = {c.claim_id: c.generator for c in claims}
    out: dict[str, dict[str, float]] = {}
    for name in names:
        log.info("baseline %s", name)
        if name == "token_logprob":
            fallback = cfg.scorers[0] if cfg.scorers else None
            out[name] = token_logprob_from_cells(cells, gens, fallback)
        elif name == "p_true":
            out[name] = PTrue(gen).score(claims)
        elif name == "llm_judge":
            out[name] = LLMJudge(helper or second or gen).score(claims)
        elif name == "semantic_entropy" and nli is not None:
            out[name] = SemanticEntropy(gen, nli, seed=seed).score(claims)
        elif name == "selfcheck_nli" and nli is not None:
            out[name] = SelfCheckNLI(gen, nli, seed=seed).score(claims)
        elif name == "cross_model":
            out[name] = CrossModelDisagreement(others, nli).score(claims)
        elif name == "sac3" and second is not None:
            out[name] = SAC3({cfg.generator: gen}, second, helper, nli).score(claims)
        elif name == "verify_when_uncertain" and second is not None:
            out[name] = VerifyWhenUncertain({cfg.generator: gen}, second, nli, seed=seed).score(claims)
        elif name == "metaqa":
            out[name] = MetaQA({cfg.generator: gen}, seed=seed).score(claims)
        else:
            log.warning("skipping baseline %s (missing NLI model or second model)", name)
    return out


def collect_claims(cfg: TrixConfig, claims: list[Claim], out_dir: str | Path, backends: dict[str, Backend],
                   nli: Optional[NLIModel] = None, baselines: list[str] | None = None, seed: int = 42,
                   mutator=None, validator=None, progress: bool = True) -> RunData:
    if validator is None:
        validator = MutationValidator(nli, cfg.ramp.nli_threshold) if nli is not None else NoValidation()
    det = TrixDetector(cfg, backends, mutator=mutator, validator=validator)
    muts = det.make_mutations(claims, progress)
    cells = det.collect_cells(claims, muts, progress)
    obs = det.collect_obs(muts, progress)
    bl = run_baselines(baselines or [], cfg, backends, nli, claims, cells, seed) if baselines else {}
    data = RunData(claims, muts, cells, obs, bl)
    data.save(out_dir, cfg)
    return data


def collect(cfg: TrixConfig, dataset: str, out_dir: str | Path, limit: int | None = None, seed: int = 42,
            dataset_kwargs: dict | None = None, baselines: list[str] | None = None, progress: bool = True) -> RunData:
    backends = build_backends(cfg)
    nli = _nli(cfg)
    items = load(dataset, limit=limit, seed=seed, **(dataset_kwargs or {}))
    gen = backends[cfg.generator]
    answers = ClaimBuilder.answer_questions(gen, items)
    labeler = Labeler(nli=nli, judge=backends.get(cfg.helper) if cfg.helper else None)
    builder = ClaimBuilder(helper=backends.get(cfg.helper) if cfg.helper else None,
                           n_paraphrases=cfg.trixl.n_paraphrases, seed=seed)
    claims = [builder.from_qa(it, a, cfg.generator, labeler.label(it, a)) for it, a in zip(items, answers)]
    claims = builder.enrich(claims)
    return collect_claims(cfg, claims, out_dir, backends, nli, baselines, seed, progress=progress)
