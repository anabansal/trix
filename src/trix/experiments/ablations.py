"""Ablations E1-E5 (report Table 11), all re-scored from one collected run.

E1  complementarity: TRIX-L only / RAMP only / fused, correlation, gain by failure type
E2  structure: raw cell scores -> flat classifier (5% and 20% labels, stronger L2)
E3  drop one prompt family at a time; negation raw vs bias-corrected (H5)
E4  RAMP: CON scored as NEG, no anchor calibration, single polarity,
    self-verification only, no NLI validation
E5  scale: one scorer fewer; add temperature-sample information (semantic entropy)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from trix.config import ALL_FAMILIES, TrixConfig
from trix.experiments.evaluate import FUSED, Variant, evaluate_once, method_metrics, negation_bias_fpr
from trix.experiments.io import RunData
from trix.ramp.calibration import Calibration
from trix.utils import write_json

REPORT_METHODS = [FUSED, "TRIX-L", "RAMP", "flat classifier"]


def default_variants(cfg: TrixConfig, data: RunData) -> list[Variant]:
    fams_present = sorted({c.family for c in data.cells} & set(ALL_FAMILIES))
    scorers = sorted({c.model for c in data.cells})
    v = [
        Variant("full"),
        Variant("E1: TRIX-L features only", fusion_features=["energy", "self_excess", "alpha"]),
        Variant("E1: RAMP features only", fusion_features=["ramp_logit_pfalse", "incoherence"]),
        Variant("E2: flat classifier (5% labels)", flat=True),
        Variant("E2: flat classifier (20% labels, L2=10)", flat=True, flat_train_frac=0.20, flat_l2=10.0),
    ]
    v += [Variant(f"E3: drop {f}", drop_families=[f]) for f in fams_present if f != "neutral"]
    v += [
        Variant("E4: CON scored as NEG", overrides={"ramp": {"con_as_neg": True}}),
        Variant("E4: no anchor calibration", overrides={"ramp": {"calibrate": False}}),
        Variant("E4: single polarity", overrides={"ramp": {"polarities": ["pos"]}}),
        Variant("E4: self-verification only", overrides={"ramp": {"self_only": True}}),
        Variant("E4: no NLI validation", keep_invalid=True),
    ]
    if len(scorers) > 2:
        gen = data.claims[0].generator if data.claims else ""
        drop = next((s for s in reversed(scorers) if s != gen), scorers[-1])
        v.append(Variant(f"E5: one scorer fewer (drop {drop})", drop_scorers=[drop]))
    if "semantic_entropy" in data.baselines:
        v.append(Variant("E5: + temperature samples (SE feature)", extra_baselines=["semantic_entropy"]))
    return v


def run_ablations(cfg: TrixConfig, data: RunData, calibration: Optional[Calibration], out_dir: str | Path,
                  seeds: Optional[list[int]] = None, variants: Optional[list[Variant]] = None) -> dict:
    seeds = seeds or cfg.seeds
    variants = variants or default_variants(cfg, data)
    rows = {}
    for var in variants:
        per = {m: {"auroc": [], "f1": []} for m in REPORT_METHODS}
        for s in seeds:
            out = evaluate_once(cfg, data, calibration, s, var)
            for m in REPORT_METHODS:
                if m in out.scores:
                    mm = method_metrics(out, m)
                    per[m]["auroc"].append(mm["auroc"])
                    per[m]["f1"].append(mm["f1"])
        rows[var.name] = {m: {k: float(np.nanmean(v)) for k, v in d.items()} for m, d in per.items() if d["auroc"]}

    full = rows.get("full", {})
    for name, r in rows.items():
        for m, d in r.items():
            if m in full:
                d["d_auroc"] = d["auroc"] - full[m]["auroc"]
                d["d_f1"] = d["f1"] - full[m]["f1"]

    extra = complementarity(cfg, data, calibration, seeds[0])
    base_out = evaluate_once(cfg, data, calibration, seeds[0])
    extra["negation_bias"] = negation_bias_fpr(base_out, data)
    result = {"variants": rows, "analysis": extra}
    out = Path(out_dir)
    write_json(out / "ablations.json", result)
    (out / "ablations.md").write_text(ablation_markdown(rows), encoding="utf-8")
    return result


def complementarity(cfg: TrixConfig, data: RunData, calibration: Optional[Calibration], seed: int) -> dict:
    """E1: correlation of the two instruments and the fused gain per failure type
    (failure types come from ``claim.meta['kind']`` when available, e.g. from
    the error taxonomy or the simulator)."""
    out = evaluate_once(cfg, data, calibration, seed)
    if "TRIX-L" not in out.scores or "RAMP" not in out.scores:
        return {}
    ids = [i for i in out.test_ids if i in out.scores["TRIX-L"] and i in out.scores["RAMP"]]
    a = np.array([out.scores["TRIX-L"][i] for i in ids])
    b = np.array([out.scores["RAMP"][i] for i in ids])
    res: dict = {"pearson_r_trixl_ramp": float(np.corrcoef(a, b)[0, 1])}
    kinds = {c.claim_id: c.meta.get("kind") for c in data.claims}
    by_kind: dict = {}
    correct = [i for i in ids if out.labels[i] == 0]
    for kind in sorted({k for k in kinds.values() if k}):
        pos = [i for i in ids if kinds.get(i) == kind and out.labels[i] == 1]
        if not pos:
            continue
        sub = pos + correct
        by_kind[kind] = {m: method_metrics(out, m, sub)["auroc"] for m in [FUSED, "TRIX-L", "RAMP"] if m in out.scores}
        for b_name in ("token_logprob", "semantic_entropy", "cross_model", "metaqa"):
            if b_name in out.scores:
                by_kind[kind][b_name] = method_metrics(out, b_name, sub)["auroc"]
    res["auroc_by_failure_type"] = by_kind
    return res


def ablation_markdown(rows: dict) -> str:
    lines = ["| Variant | Fused AUROC (Δ) | TRIX-L AUROC (Δ) | RAMP AUROC (Δ) | Fused F1 (Δ) | Flat AUROC |",
             "|---|---|---|---|---|---|"]

    def cell(d, k="auroc"):
        if not d:
            return "–"
        delta = d.get(f"d_{k}")
        return f"{d[k]:.3f}" + (f" ({delta:+.3f})" if delta is not None else "")

    for name, r in rows.items():
        lines.append(
            f"| {name} | {cell(r.get(FUSED))} | {cell(r.get('TRIX-L'))} | {cell(r.get('RAMP'))} | "
            f"{cell(r.get(FUSED), 'f1')} | {cell(r.get('flat classifier')) if 'flat classifier' in r else '–'} |"
        )
    return "\n".join(lines) + "\n"
