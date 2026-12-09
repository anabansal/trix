"""Build RAMP's anchor calibration (report Sec. 10.3): 2,500 PopQA / Wikidata
anchors disjoint from the test set, run through mutate -> validate -> verify,
then Beta likelihoods per (verifier, relation, polarity). Reports held-out
anchor ECE of P(false)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import numpy as np

from trix.backends import build_backends
from trix.config import TrixConfig
from trix.eval.metrics import ece
from trix.experiments.io import RunData
from trix.pipeline import TrixDetector
from trix.ramp.anchors import anchors_from_popqa, calibration_records
from trix.ramp.calibration import Calibration
from trix.ramp.inference import RampInference
from trix.ramp.validate import MutationValidator, NoValidation
from trix.types import Claim
from trix.utils import write_json


def fit_from_anchor_run(cfg: TrixConfig, data: RunData, holdout: float = 0.2, seed: int = 0) -> tuple[Calibration, dict]:
    claims = list(data.claims)
    random.Random(seed).shuffle(claims)
    n_hold = int(len(claims) * holdout)
    hold, fit = claims[:n_hold], claims[n_hold:]
    fit_ids = {c.claim_id for c in fit}
    recs = calibration_records(fit, data.mutations, [o for o in data.obs if o.claim_id in fit_ids])
    calib = Calibration.fit(recs, min_n=cfg.ramp.min_anchor_n, eps=cfg.ramp.y_eps)
    metrics: dict = {"n_anchor_claims": len(claims), "n_records": len(recs)}
    if hold:
        valid = data.valid_mutations
        hold_ids = {c.claim_id for c in hold}
        r = cfg.ramp
        inf = RampInference(calib, r.prior_false, r.rho, r.rho_ent, r.relation_noise, r.con_as_neg,
                            polarities=r.polarities)
        res = inf.infer_all([o for o in data.obs if o.claim_id in hold_ids and o.mutation_id in valid])
        z_false = {c.claim_id: (0 if c.meta["z_true"] else 1) for c in hold}
        ids = [cid for cid in res if cid in z_false]
        metrics["heldout_ece"] = ece(np.array([res[i].p_false for i in ids]), np.array([z_false[i] for i in ids]))
        metrics["n_heldout"] = len(ids)
    return calib, metrics


def build_calibration(cfg: TrixConfig, out_dir: str | Path, n: int = 2500, exclude_ids: Optional[set[str]] = None,
                      seed: int = 0, world=None, progress: bool = True) -> tuple[Calibration, dict]:
    out = Path(out_dir)
    if world is not None:
        from trix.sim import SimMutator, SimValidator

        claims: list[Claim] = world.make_anchor_claims(n)
        backends = build_backends(cfg, world=world)
        det = TrixDetector(cfg, backends, mutator=SimMutator(world), validator=SimValidator())
    else:
        from trix.data.datasets import popqa_rows

        anchors = anchors_from_popqa(popqa_rows(), n, seed=seed, exclude_ids=exclude_ids)
        claims = [a.to_claim() for a in anchors]
        backends = build_backends(cfg)
        if cfg.ramp.nli_enabled:
            from trix.nli import HFNLI

            validator = MutationValidator(HFNLI(cfg.ramp.nli_model), cfg.ramp.nli_threshold)
        else:
            validator = NoValidation()
        det = TrixDetector(cfg, backends, validator=validator)
    muts = det.make_mutations(claims, progress)
    obs = det.collect_obs(muts, progress)
    data = RunData(claims, muts, [], obs)
    data.save(out / "anchor_run", cfg)
    calib, metrics = fit_from_anchor_run(cfg, data, seed=seed)
    calib.save(out / "calibration.json")
    write_json(out / "calibration_metrics.json", metrics)
    return calib, metrics
