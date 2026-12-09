"""Phase 3 (report Sec. 9, Table 14): long-form (FActScore biographies) and
RAG (RAGTruth). Claims are atomic facts / response sentences; collection and
scoring reuse the short-form machinery, and metrics are claim-level P / R / F1
and span-level (character overlap) P / R / F1."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np

from trix.backends import build_backends
from trix.claims import ClaimBuilder
from trix.config import TrixConfig
from trix.data.datasets import load_factscore_labeled, load_ragtruth
from trix.eval.metrics import span_prf
from trix.experiments.collect import _nli, collect_claims
from trix.experiments.evaluate import FUSED, evaluate_once
from trix.experiments.io import RunData
from trix.ramp.calibration import Calibration
from trix.types import Claim
from trix.utils import write_json


def factscore_claims(path: str, generator: str, limit: Optional[int] = None) -> list[Claim]:
    rows = load_factscore_labeled(path)[:limit]
    claims = []
    for r in rows:
        for j, (fact, label) in enumerate(r["facts"]):
            claims.append(
                Claim(claim_id=f"{r['item_id']}::{j}", item_id=r["item_id"],
                      question=r["question"] or f"Tell me a bio of {r['entity']}.",
                      answer=fact, text=fact, generator=generator, label=label,
                      meta={"dataset": "factscore", "entity": r["entity"], "longform": True})
            )
    return claims


def ragtruth_claims(root: str, generator_name: str = "ragtruth", limit: Optional[int] = None) -> list[Claim]:
    """One claim per response sentence; label 1 if it overlaps an annotated span."""
    rows = load_ragtruth(root)[:limit]
    claims = []
    for r in rows:
        text = r["response"]
        for j, m in enumerate(re.finditer(r"[^.!?]+[.!?]?", text)):
            sent = m.group(0).strip()
            if len(sent) < 3:
                continue
            s, e = m.start(), m.end()
            label = int(any(a < e and b > s for a, b in r["spans"]))
            claims.append(
                Claim(claim_id=f"{r['item_id']}::{j}", item_id=r["item_id"], question=r["question"], answer=sent,
                      text=sent, generator=r.get("model") or generator_name, context=r["context"], label=label,
                      meta={"dataset": "ragtruth", "longform": True, "start": s, "end": e,
                            "gold_spans": r["spans"]})
            )
    return claims


def collect_longform(cfg: TrixConfig, claims: list[Claim], out_dir: str | Path, baselines: list[str] | None = None) -> RunData:
    backends = build_backends(cfg)
    builder = ClaimBuilder(helper=backends.get(cfg.helper) if cfg.helper else None, n_paraphrases=cfg.trixl.n_paraphrases)
    claims = builder.enrich(claims)
    return collect_claims(cfg, claims, out_dir, backends, _nli(cfg), baselines)


def longform_metrics(cfg: TrixConfig, data: RunData, calibration: Optional[Calibration], seed: int,
                     out_dir: str | Path | None = None, baseline: Optional[str] = None) -> dict:
    out = evaluate_once(cfg, data, calibration, seed)
    by_id = {c.claim_id: c for c in data.claims}
    res = {}
    for method in [m for m in (FUSED, "TRIX-L", "RAMP", baseline) if m and m in out.scores]:
        sc = out.scores[method]
        tr = [i for i in out.train_ids if i in sc]
        # Threshold maximising F1 on the training split.
        from trix.eval.metrics import best_f1_threshold

        thr = best_f1_threshold(np.array([out.labels[i] for i in tr]), np.array([sc[i] for i in tr]))
        test = [i for i in out.test_ids if i in sc]
        pred = {i: sc[i] >= thr for i in test}
        y = {i: out.labels[i] == 1 for i in test}
        tp = sum(pred[i] and y[i] for i in test)
        fp = sum(pred[i] and not y[i] for i in test)
        fn = sum(not pred[i] and y[i] for i in test)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        entry = {"claim_precision": p, "claim_recall": r, "claim_f1": 2 * p * r / (p + r) if p + r else 0.0}
        # Span level for RAG responses: flagged sentences vs annotated spans.
        responses: dict[str, list[str]] = {}
        for i in test:
            if "gold_spans" in by_id[i].meta:
                responses.setdefault(by_id[i].item_id, []).append(i)
        if responses:
            prf = []
            for _, cids in responses.items():
                pred_spans = [(by_id[i].meta["start"], by_id[i].meta["end"]) for i in cids if pred[i]]
                gold = [tuple(s) for s in by_id[cids[0]].meta["gold_spans"]]
                prf.append(span_prf(pred_spans, gold))
            arr = np.array(prf)
            entry.update({"span_precision": float(arr[:, 0].mean()), "span_recall": float(arr[:, 1].mean()),
                          "span_f1": float(arr[:, 2].mean())})
        res[method] = entry
    if out_dir:
        write_json(Path(out_dir) / "longform.json", res)
    return res
