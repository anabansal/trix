"""Phase 4 (report Sec. 10): conformal risk vs abstention (Table 15), error
taxonomy of flagged claims (Table 17), mutation validation statistics
(Table 16) and scorer-strength analysis (Table 13)."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

from trix.conformal import calibrate, risk_table
from trix.config import TrixConfig
from trix.experiments.evaluate import FUSED, evaluate_once
from trix.experiments.io import RunData
from trix.ramp.calibration import Calibration, UncalibratedLikelihood
from trix.ramp.inference import RampInference
from trix.utils import write_json


def conformal_experiment(cfg: TrixConfig, data: RunData, calibration: Optional[Calibration], seed: int,
                         out_dir: str | Path | None = None) -> list[dict]:
    out = evaluate_once(cfg, data, calibration, seed)
    ids = [i for i in out.test_ids if i in out.scores[FUSED]]
    random.Random(seed).shuffle(ids)
    n_cal = min(cfg.conformal.cal_size, len(ids) // 3)
    cal, test = ids[:n_cal], ids[n_cal : n_cal + cfg.conformal.test_size]
    s = out.scores[FUSED]
    rows = risk_table(
        np.array([s[i] for i in cal]), np.array([out.labels[i] for i in cal]),
        np.array([s[i] for i in test]), np.array([out.labels[i] for i in test]),
        cfg.conformal.alphas, cfg.conformal.mode, cfg.conformal.delta,
    )
    res = [{"n_cal": len(cal), "n_test": len(test), **r.__dict__} for r in rows]
    if out_dir:
        write_json(Path(out_dir) / "conformal.json", res)
    return res


def error_taxonomy(cfg: TrixConfig, data: RunData, calibration: Optional[Calibration], seed: int,
                   alpha: float = 0.05, out_dir: str | Path | None = None) -> dict:
    """Reasons for every flagged test claim at a conformal target alpha."""
    out = evaluate_once(cfg, data, calibration, seed)
    s = out.scores[FUSED]
    ids = [i for i in out.test_ids if i in s]
    random.Random(seed).shuffle(ids)
    n_cal = min(cfg.conformal.cal_size, len(ids) // 3)
    cal, test = ids[:n_cal], ids[n_cal:]
    lam = calibrate(np.array([s[i] for i in cal]), np.array([out.labels[i] for i in cal]), alpha,
                    cfg.conformal.mode, cfg.conformal.delta)
    flagged = [i for i in test if s[i] >= lam]
    reasons = Counter(out.detector.reasons.reason(out.instruments.trixl.get(i), out.instruments.ramp.get(i))
                      for i in flagged)
    n = max(1, len(flagged))
    res = {
        "alpha": alpha,
        "threshold": lam,
        "n_flagged": len(flagged),
        "precision_of_flags": float(np.mean([out.labels[i] for i in flagged])) if flagged else float("nan"),
        "reasons": {k: {"count": v, "share": v / n} for k, v in reasons.most_common()},
    }
    if out_dir:
        write_json(Path(out_dir) / "taxonomy.json", res)
    return res


def mutation_stats(data: RunData) -> dict:
    muts = [m for m in data.mutations if m.meta.get("subtype") != "base"]
    total = len(muts)
    rej = Counter(m.reject_reason for m in muts if m.valid is False)
    n_rej = sum(rej.values())
    by_rel = Counter((m.relation, m.valid is not False) for m in muts)
    return {
        "total": total,
        "rejected": n_rej,
        "rejected_share": n_rej / total if total else float("nan"),
        "by_reason": {k: {"count": v, "share": v / total} for k, v in rej.items()},
        "valid": total - n_rej,
        "by_relation": {f"{r}:{'valid' if ok else 'rejected'}": v for (r, ok), v in by_rel.items()},
    }


def scorer_strength(cfg: TrixConfig, data: RunData, calibration: Optional[Calibration], generator: str,
                    verifier: str, threshold: float = 0.5) -> dict:
    """Table 13: false-positive rate on correct answers of generator ``generator``
    when RAMP uses a single verifier, before and after anchor calibration."""
    claims = [c for c in data.claims if c.generator == generator and c.label == 0]
    ids = {c.claim_id for c in claims}
    valid = data.valid_mutations
    obs = [o for o in data.obs if o.claim_id in ids and o.model == verifier and o.mutation_id in valid]
    r = cfg.ramp
    out = {}
    for name, lik in (("raw", UncalibratedLikelihood(r.uncalibrated_strength, r.y_eps)), ("calibrated", calibration)):
        if lik is None:
            continue
        inf = RampInference(lik, r.prior_false, r.rho, r.rho_ent, r.relation_noise, r.con_as_neg, polarities=r.polarities)
        res = inf.infer_all(obs)
        vals = [v.p_false for v in res.values()]
        out[f"fpr_{name}"] = float(np.mean([v >= threshold for v in vals])) if vals else float("nan")
    out["n_correct_claims"] = len(ids)
    return out
