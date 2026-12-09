"""Phase 1/2 evaluation (report Tables 7-10, 12, 13).

For each seed: fit the TRIX-L effects on all claims without labels (the fit is
label-free), compute instrument scores, split the labelled claims into a small
fusion-training split (default 5%) and a test split, train the stackers, and
score every method on the test split. Thresholds for F1 / false-alarm rate
are chosen on the training split, never on the test split.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from trix.config import TrixConfig
from trix.eval.metrics import auroc, best_f1_threshold, fpr_at_tpr, summary
from trix.eval.stats import bootstrap_ci, delong_test
from trix.experiments.io import RunData
from trix.fusion import LogisticFusion, build_features
from trix.pipeline import InstrumentScores, TrixDetector
from trix.ramp.calibration import Calibration
from trix.utils import write_json

TRIXL_FEATURES = ["energy", "self_excess", "alpha"]
FUSED = "TRIX (fused)"


@dataclass
class Variant:
    name: str = "full"
    overrides: dict = field(default_factory=dict)  # nested cfg overrides
    drop_families: list[str] = field(default_factory=list)
    drop_scorers: list[str] = field(default_factory=list)
    drop_verifiers: list[str] = field(default_factory=list)
    keep_invalid: bool = False
    fusion_features: Optional[list[str]] = None
    flat: bool = False
    flat_train_frac: Optional[float] = None
    flat_l2: float = 1.0
    extra_baselines: list[str] = field(default_factory=list)


@dataclass
class EvalOutput:
    seed: int
    train_ids: list[str]
    test_ids: list[str]
    labels: dict[str, int]
    scores: dict[str, dict[str, float]]
    instruments: InstrumentScores
    detector: TrixDetector


def apply_overrides(cfg: TrixConfig, overrides: dict) -> TrixConfig:
    cfg = copy.deepcopy(cfg)
    for section, values in overrides.items():
        target = getattr(cfg, section)
        if isinstance(values, dict):
            for k, v in values.items():
                setattr(target, k, v)
        else:
            setattr(cfg, section, values)
    return cfg


def split_ids(labelled: list[str], labels: dict[str, int], seed: int, train_frac: float,
              min_train: int = 20) -> tuple[list[str], list[str]]:
    ids = sorted(labelled)
    random.Random(seed).shuffle(ids)
    n_train = min(len(ids) - 1, max(min_train, int(round(train_frac * len(ids)))))
    train, test = ids[:n_train], ids[n_train:]
    # Make sure both classes appear in the training split.
    for cls in (0, 1):
        if not any(labels[i] == cls for i in train):
            j = next((k for k, i in enumerate(test) if labels[i] == cls), None)
            if j is not None:
                train.append(test.pop(j))
    return train, test


def _stack(X: np.ndarray, ids: list[str], train: list[str], labels: dict[str, int], l2: float, seed: int) -> dict[str, float]:
    pos = {cid: i for i, cid in enumerate(ids)}
    tr = [pos[i] for i in train if i in pos]
    model = LogisticFusion(l2=l2, seed=seed).fit(X[tr], np.array([labels[ids[i]] for i in tr]))
    p = model.predict_proba(X)
    return {cid: float(v) for cid, v in zip(ids, p)}


def flat_features(data: RunData, ids: list[str], families: set[str], drop_scorers: set[str]) -> np.ndarray:
    """Ablation E2: the raw cell scores, one column per (prompt, model)."""
    cols = sorted({(c.prompt_id, c.model) for c in data.cells if c.family in families and c.model not in drop_scorers})
    col_idx = {k: j for j, k in enumerate(cols)}
    row_idx = {cid: i for i, cid in enumerate(ids)}
    X = np.full((len(ids), len(cols)), np.nan)
    for c in data.cells:
        k = (c.prompt_id, c.model)
        if c.claim_id in row_idx and k in col_idx:
            X[row_idx[c.claim_id], col_idx[k]] = c.support
    return X


def evaluate_once(cfg: TrixConfig, data: RunData, calibration: Optional[Calibration], seed: int,
                  variant: Variant | None = None) -> EvalOutput:
    variant = variant or Variant()
    cfg = apply_overrides(cfg, variant.overrides)
    cfg.trixl.families = [f for f in cfg.trixl.families if f not in variant.drop_families]
    fams = set(cfg.trixl.families)
    cells = [c for c in data.cells if c.model not in set(variant.drop_scorers) and c.family in fams]
    obs = [o for o in data.obs if o.model not in set(variant.drop_verifiers)]

    det = TrixDetector(cfg, backends={})
    det.set_calibration(calibration)
    if cells:
        det.fit_effects(cells)  # label-free, on every claim
    valid = None if variant.keep_invalid else data.valid_mutations
    inst = det.instrument_scores(data.claims, cells, obs, valid)

    labels = {c.claim_id: int(c.label) for c in data.claims if c.label is not None}
    train, test = split_ids(list(labels), labels, seed, cfg.fusion.train_frac)
    ids = [c.claim_id for c in data.claims]

    scores: dict[str, dict[str, float]] = {}
    if inst.trixl:
        scores["TRIX-L energy (label-free)"] = {cid: t.energy for cid, t in inst.trixl.items()}
        X = build_features(ids, inst.trixl, None, TRIXL_FEATURES)
        scores["TRIX-L"] = _stack(X, ids, train, labels, cfg.fusion.l2, seed)
    if inst.ramp:
        scores["RAMP"] = {cid: r.p_false for cid, r in inst.ramp.items()}

    feats = variant.fusion_features or cfg.fusion.features
    X = build_features(ids, inst.trixl, inst.ramp, feats)
    if variant.extra_baselines:
        extra = np.array([[data.baselines.get(b, {}).get(cid, np.nan) for b in variant.extra_baselines] for cid in ids])
        X = np.hstack([X, extra])
    if np.isfinite(X).any():
        scores[FUSED] = _stack(X, ids, train, labels, cfg.fusion.l2, seed)
    if inst.ramp:
        det.reasons.fit(inst.ramp)

    if variant.flat:
        frac = variant.flat_train_frac or cfg.fusion.train_frac
        ftrain, _ = split_ids(list(labels), labels, seed, frac)
        Xf = flat_features(data, ids, fams, set(variant.drop_scorers))
        scores["flat classifier"] = _stack(Xf, ids, ftrain, labels, variant.flat_l2, seed)

    for name, sc in data.baselines.items():
        scores[name] = sc
    return EvalOutput(seed, train, test, labels, scores, inst, det)


def method_metrics(out: EvalOutput, method: str, ids: Optional[list[str]] = None) -> dict:
    sc = out.scores[method]
    ids = [i for i in (ids or out.test_ids) if i in sc]
    tr = [i for i in out.train_ids if i in sc]
    y = np.array([out.labels[i] for i in ids])
    s = np.array([sc[i] for i in ids])
    thr = best_f1_threshold(np.array([out.labels[i] for i in tr]), np.array([sc[i] for i in tr])) if tr else None
    return summary(y, s, thr)


def _arrays(out: EvalOutput, method: str, ids: list[str]):
    sc = out.scores[method]
    ids = [i for i in ids if i in sc]
    return np.array([out.labels[i] for i in ids]), np.array([sc[i] for i in ids]), ids


def subset_reports(out: EvalOutput, data: RunData, methods: list[str]) -> dict:
    by_id = {c.claim_id: c for c in data.claims}
    rep: dict = {}
    # H1: semantic entropy ~ 0 subset
    if "semantic_entropy" in out.scores:
        se = out.scores["semantic_entropy"]
        ids = [i for i in out.test_ids if i in se and se[i] < 1e-6]
        rep["se_zero"] = {"n": len(ids), **{m: method_metrics(out, m, ids)["auroc"] for m in methods}}
    # H2: popularity quartiles
    pops = {i: by_id[i].meta.get("popularity") for i in out.test_ids}
    pops = {i: float(p) for i, p in pops.items() if p is not None}
    if len(pops) >= 8:
        qs = np.quantile(list(pops.values()), [0.25, 0.5, 0.75])
        rep["popularity_quartiles"] = {}
        for q in range(4):
            lo = -np.inf if q == 0 else qs[q - 1]
            hi = np.inf if q == 3 else qs[q]
            ids = [i for i, p in pops.items() if lo <= p < hi or (q == 3 and p >= lo)]
            rep["popularity_quartiles"][f"Q{q + 1}"] = {"n": len(ids), **{m: method_metrics(out, m, ids)["auroc"] for m in methods}}
    # Per generator (Table 12)
    gens = sorted({by_id[i].generator for i in out.test_ids})
    if len(gens) > 1:
        rep["per_generator"] = {
            g: {m: method_metrics(out, m, [i for i in out.test_ids if by_id[i].generator == g])["auroc"] for m in methods}
            for g in gens
        }
    # Per dataset
    dsets = sorted({by_id[i].meta.get("dataset", "?") for i in out.test_ids})
    if len(dsets) > 1:
        rep["per_dataset"] = {
            d: {m: method_metrics(out, m, [i for i in out.test_ids if by_id[i].meta.get("dataset") == d])["auroc"]
                for m in methods}
            for d in dsets
        }
    return rep


def negation_bias_fpr(out: EvalOutput, data: RunData, tpr: float = 0.95) -> dict:
    """H5 / E3-negation: FPR on true claims of the negation family, raw cell
    supports vs bias-corrected residuals."""
    det = out.detector
    neg_cells = [c for c in data.cells if c.family == "negation"]
    if not neg_cells or det.effects is None:
        return {}
    raw: dict[str, list[float]] = {}
    for c in neg_cells:
        raw.setdefault(c.claim_id, []).append(-c.support)
    res = det.decomposer.transform(det.effects, neg_cells)
    # Re-centre with each claim's alpha from the full fit so only the negation residual remains.
    full = det.decomposer.transform(det.effects, [c for c in data.cells if c.family in set(det.cfg.trixl.families)])
    corrected = {}
    for cid, r in res.items():
        if cid in full:
            corrected[cid] = -float(np.mean(r.residuals + r.alpha - full[cid].alpha))
    out_d = {}
    for name, sc in (("raw", {k: float(np.mean(v)) for k, v in raw.items()}), ("corrected", corrected)):
        ids = [i for i in out.test_ids if i in sc]
        y = np.array([out.labels[i] for i in ids])
        s = np.array([sc[i] for i in ids])
        out_d[f"fpr_true_claims_{name}"] = fpr_at_tpr(y, s, tpr)
        out_d[f"auroc_{name}"] = auroc(y, s)
    return out_d


def evaluate(cfg: TrixConfig, data: RunData, calibration: Optional[Calibration], out_dir: str | Path,
             seeds: Optional[list[int]] = None, n_boot: Optional[int] = None) -> dict:
    seeds = seeds or cfg.seeds
    n_boot = n_boot or cfg.bootstrap_resamples
    outs = [evaluate_once(cfg, data, calibration, s) for s in seeds]
    methods = list(outs[0].scores)

    per_seed = [{m: method_metrics(o, m) for m in methods} for o in outs]
    mean = {
        m: {k: float(np.nanmean([ps[m][k] for ps in per_seed])) for k in per_seed[0][m] if k != "threshold"}
        for m in methods
    }
    main = outs[0]
    ci = {}
    for m in methods:
        y, s, _ = _arrays(main, m, main.test_ids)
        _, lo, hi = bootstrap_ci(auroc, y, s, n_boot, seed=main.seed)
        ci[m] = {"auroc_lo": lo, "auroc_hi": hi}

    delong = {}
    if FUSED in main.scores:
        for m in methods:
            if m == FUSED:
                continue
            common = [i for i in main.test_ids if i in main.scores[m] and i in main.scores[FUSED]]
            y = np.array([main.labels[i] for i in common])
            a = np.array([main.scores[FUSED][i] for i in common])
            b = np.array([main.scores[m][i] for i in common])
            _, _, p = delong_test(y, a, b)
            delong[m] = p

    results = {
        "seeds": seeds,
        "n_claims": len(data.claims),
        "n_test": len(main.test_ids),
        "hallucination_rate": float(np.mean([main.labels[i] for i in main.test_ids])),
        "mean_over_seeds": mean,
        "auroc_ci_seed0": ci,
        "delong_p_fused_vs": delong,
        "subsets_seed0": subset_reports(main, data, methods),
        "negation_bias_seed0": negation_bias_fpr(main, data),
    }
    out = Path(out_dir)
    write_json(out / "results.json", results)
    (out / "results.md").write_text(results_markdown(results), encoding="utf-8")
    return results


def results_markdown(results: dict) -> str:
    mean, ci, dl = results["mean_over_seeds"], results["auroc_ci_seed0"], results["delong_p_fused_vs"]
    lines = [
        f"Claims: {results['n_claims']}  test: {results['n_test']}  hallucination rate: {results['hallucination_rate']:.3f}  "
        f"seeds: {results['seeds']}",
        "",
        "| Method | AUROC | 95% CI (seed 0) | AUPRC | FPR@95%TPR | F1 | False alarm | DeLong p vs fused |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m, v in sorted(mean.items(), key=lambda kv: -np.nan_to_num(kv[1]["auroc"])):
        p = dl.get(m)
        lines.append(
            f"| {m} | {v['auroc']:.3f} | [{ci[m]['auroc_lo']:.3f}, {ci[m]['auroc_hi']:.3f}] | {v['auprc']:.3f} | "
            f"{v['fpr95']:.3f} | {v['f1']:.3f} | {v['false_alarm']:.3f} | {'' if p is None else f'{p:.2g}'} |"
        )
    return "\n".join(lines) + "\n"
