"""Command-line interface.

    trix demo        synthetic CPU run of every stage
    trix collect     collect a run on a dataset (GPU / API)
    trix anchors     build RAMP anchor calibration
    trix evaluate    main tables for a collected run
    trix ablate      ablations E1-E5
    trix conformal   conformal risk vs abstention
    trix taxonomy    error taxonomy of flagged claims
    trix mutations   mutation validation statistics
    trix longform    collect FActScore / RAGTruth runs
    trix fit         fit + save a detector (effects, fusion, threshold)
    trix detect      score new question/answer pairs with a saved detector
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from trix.config import load_config


def _calib(path: str | None):
    if not path:
        return None
    from trix.ramp.calibration import Calibration

    return Calibration.load(path)


def _load_runs(paths: list[str]):
    from trix.experiments.io import RunData

    data = RunData.load(paths[0])
    for p in paths[1:]:
        data = data.merge(RunData.load(p))
    return data


def _seeds(s: str | None, cfg) -> list[int]:
    return [int(x) for x in s.split(",")] if s else cfg.seeds


def cmd_demo(a):
    from trix.experiments.simulate import demo

    summary = demo(a.out, a.n_claims, a.n_anchors, a.seed, ablations=not a.no_ablations)
    print((Path(a.out) / "eval" / "results.md").read_text())
    if not a.no_ablations:
        print((Path(a.out) / "eval" / "ablations.md").read_text())
    print("Conformal:", json.dumps(summary["conformal"], indent=1))
    print("SYNTHETIC data: these numbers test the code, they are not results on real LLMs.")


def cmd_collect(a):
    from trix.experiments.collect import collect

    cfg = load_config(a.config)
    if a.generator:
        cfg.generator = a.generator
    kw = json.loads(a.dataset_kwargs) if a.dataset_kwargs else {}
    if a.path:
        kw["path"] = a.path
    bl = a.baselines.split(",") if a.baselines else []
    data = collect(cfg, a.dataset, a.out, limit=a.limit, seed=a.seed, dataset_kwargs=kw, baselines=bl)
    print(f"collected {len(data.claims)} claims, {len(data.cells)} cells, {len(data.obs)} observations -> {a.out}")


def cmd_anchors(a):
    from trix.experiments.anchors import build_calibration
    from trix.experiments.io import RunData

    cfg = load_config(a.config)
    exclude = set()
    for run in a.exclude_runs or []:
        exclude |= {str(c.meta.get("raw_id")) for c in RunData.load(run).claims if c.meta.get("raw_id") is not None}
    _, metrics = build_calibration(cfg, a.out, n=a.n, exclude_ids=exclude, seed=a.seed)
    print(json.dumps(metrics, indent=2))


def cmd_evaluate(a):
    from trix.experiments.evaluate import evaluate

    cfg = load_config(a.config)
    res = evaluate(cfg, _load_runs(a.runs), _calib(a.calibration), a.out, seeds=_seeds(a.seeds, cfg))
    print((Path(a.out) / "results.md").read_text())
    if res.get("subsets_seed0"):
        print(json.dumps(res["subsets_seed0"], indent=1))


def cmd_ablate(a):
    from trix.experiments.ablations import run_ablations

    cfg = load_config(a.config)
    run_ablations(cfg, _load_runs(a.runs), _calib(a.calibration), a.out, seeds=_seeds(a.seeds, cfg))
    print((Path(a.out) / "ablations.md").read_text())


def cmd_conformal(a):
    from trix.experiments.risk import conformal_experiment

    cfg = load_config(a.config)
    rows = conformal_experiment(cfg, _load_runs(a.runs), _calib(a.calibration), _seeds(a.seeds, cfg)[0], a.out)
    print("| Target | Achieved | Abstention | Coverage |\n|---|---|---|---|")
    for r in rows:
        print(f"| {r['target']:.0%} | {r['achieved_risk']:.2%} | {r['abstention']:.2%} | {r['coverage']:.2%} |")


def cmd_taxonomy(a):
    from trix.experiments.risk import error_taxonomy

    cfg = load_config(a.config)
    print(json.dumps(error_taxonomy(cfg, _load_runs(a.runs), _calib(a.calibration), _seeds(a.seeds, cfg)[0],
                                    a.alpha, a.out), indent=2))


def cmd_mutations(a):
    from trix.experiments.risk import mutation_stats

    print(json.dumps(mutation_stats(_load_runs(a.runs)), indent=2))


def cmd_longform(a):
    from trix.experiments.longform import collect_longform, factscore_claims, ragtruth_claims

    cfg = load_config(a.config)
    if a.kind == "factscore":
        claims = factscore_claims(a.path, cfg.generator, a.limit)
    else:
        claims = ragtruth_claims(a.path, limit=a.limit)
    data = collect_longform(cfg, claims, a.out, a.baselines.split(",") if a.baselines else None)
    print(f"collected {len(data.claims)} claims -> {a.out}")


def cmd_fit(a):
    """Fit effects, fusion and a conformal threshold on collected runs and save
    a detector directory usable by `trix detect`."""
    import random

    import numpy as np

    from trix.pipeline import TrixDetector

    cfg = load_config(a.config)
    data = _load_runs(a.runs)
    det = TrixDetector(cfg, {})
    det.set_calibration(_calib(a.calibration))
    fams = set(cfg.trixl.families)
    det.fit_effects([c for c in data.cells if c.family in fams])
    inst = det.instrument_scores(data.claims, data.cells, data.obs, data.valid_mutations)
    labelled = sorted(c.claim_id for c in data.claims if c.label is not None)
    labels = {c.claim_id: int(c.label) for c in data.claims if c.label is not None}
    random.Random(a.seed).shuffle(labelled)
    n_cal = min(cfg.conformal.cal_size, len(labelled) // 2)
    cal, fit = labelled[:n_cal], labelled[n_cal:]
    det.fit_fusion(fit, [labels[i] for i in fit], inst, seed=a.seed)
    fused = det.fused_scores(cal, inst)
    lam = det.calibrate_threshold(fused, np.array([labels[i] for i in cal]), a.alpha)
    det.save(a.out)
    print(f"saved detector to {a.out} (threshold {lam:.4f} at target risk {a.alpha})")


def cmd_detect(a):
    from trix.backends import build_backends
    from trix.claims import ClaimBuilder
    from trix.nli import HFNLI
    from trix.pipeline import TrixDetector
    from trix.ramp.validate import MutationValidator, NoValidation
    from trix.types import QAItem

    cfg = load_config(a.config)
    backends = build_backends(cfg)
    validator = MutationValidator(HFNLI(cfg.ramp.nli_model)) if cfg.ramp.nli_enabled else NoValidation()
    det = TrixDetector(cfg, backends, validator=validator).load(a.model_dir)
    builder = ClaimBuilder(helper=backends.get(cfg.helper) if cfg.helper else None, n_paraphrases=cfg.trixl.n_paraphrases)
    item = QAItem(item_id="input", question=a.question, gold_answers=[])
    answer = a.answer or ClaimBuilder.answer_questions(backends[cfg.generator], [item])[0]
    claims = builder.enrich([builder.from_qa(item, answer, cfg.generator)])
    for d in det.run(claims, progress=False):
        print(json.dumps({"question": a.question, "answer": answer, **d.to_dict()}, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="trix", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("demo", help="synthetic CPU run of every stage")
    s.add_argument("--out", default="runs/sim_demo")
    s.add_argument("--n-claims", type=int, default=800)
    s.add_argument("--n-anchors", type=int, default=400)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--no-ablations", action="store_true")
    s.set_defaults(fn=cmd_demo)

    s = sub.add_parser("collect", help="collect a run on a dataset")
    s.add_argument("--config", required=True)
    s.add_argument("--dataset", required=True, help="popqa | triviaqa | nq_open | truthfulqa | hotpotqa | freshqa | jsonl")
    s.add_argument("--path", help="local file for freshqa / jsonl")
    s.add_argument("--dataset-kwargs", help="JSON dict of extra loader arguments")
    s.add_argument("--generator", help="override cfg.generator (leave-one-generator-out)")
    s.add_argument("--limit", type=int)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--baselines", help="comma list, e.g. token_logprob,semantic_entropy,metaqa")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_collect)

    s = sub.add_parser("anchors", help="build RAMP anchor calibration from PopQA")
    s.add_argument("--config", required=True)
    s.add_argument("--n", type=int, default=2500)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--exclude-runs", nargs="*", help="runs whose PopQA ids must not be anchors")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_anchors)

    for name, fn, helptext in (
        ("evaluate", cmd_evaluate, "main tables for collected runs"),
        ("ablate", cmd_ablate, "ablations E1-E5"),
        ("conformal", cmd_conformal, "conformal risk vs abstention"),
        ("taxonomy", cmd_taxonomy, "error taxonomy of flagged claims"),
    ):
        s = sub.add_parser(name, help=helptext)
        s.add_argument("--config", required=True)
        s.add_argument("--runs", nargs="+", required=True)
        s.add_argument("--calibration", help="calibration.json from `trix anchors`")
        s.add_argument("--seeds", help="comma list (default: config seeds)")
        s.add_argument("--out", required=True)
        if name == "taxonomy":
            s.add_argument("--alpha", type=float, default=0.05)
        s.set_defaults(fn=fn)

    s = sub.add_parser("mutations", help="mutation validation statistics")
    s.add_argument("--runs", nargs="+", required=True)
    s.set_defaults(fn=cmd_mutations)

    s = sub.add_parser("longform", help="collect FActScore / RAGTruth runs")
    s.add_argument("--config", required=True)
    s.add_argument("--kind", choices=["factscore", "ragtruth"], required=True)
    s.add_argument("--path", required=True, help="FActScore labeled .jsonl or RAGTruth dataset dir")
    s.add_argument("--limit", type=int)
    s.add_argument("--baselines")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_longform)

    s = sub.add_parser("fit", help="fit and save a detector for `trix detect`")
    s.add_argument("--config", required=True)
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--calibration")
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_fit)

    s = sub.add_parser("detect", help="score a new question (and optional answer)")
    s.add_argument("--config", required=True)
    s.add_argument("--model-dir", required=True, help="directory written by TrixDetector.save")
    s.add_argument("--question", required=True)
    s.add_argument("--answer")
    s.set_defaults(fn=cmd_detect)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
