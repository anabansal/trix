"""CPU-only end-to-end run on the synthetic world (``trix demo``).

Exercises every stage: anchors -> calibration, mutate -> validate -> verify,
TRIX-L cells, robust fit, fusion, evaluation, ablations and conformal. The
numbers it prints are SYNTHETIC and say nothing about real LLMs.
"""

from __future__ import annotations

from pathlib import Path

from trix.config import ModelSpec, TrixConfig, load_config
from trix.experiments.ablations import run_ablations
from trix.experiments.anchors import build_calibration
from trix.experiments.collect import collect_claims
from trix.experiments.evaluate import evaluate
from trix.experiments.io import RunData
from trix.experiments.risk import conformal_experiment, error_taxonomy, mutation_stats
from trix.sim import SimMutator, SimValidator, SimWorld
from trix.utils import write_json

SIM_MODELS = ["llama", "qwen", "mistral", "gemma"]


def sim_config(base: TrixConfig | None = None, generator: str = "llama") -> TrixConfig:
    cfg = base or load_config(None)
    cfg.models = [ModelSpec(name=m, kind="sim") for m in SIM_MODELS]
    cfg.generator = generator
    cfg.scorers = list(SIM_MODELS)
    cfg.verifiers = list(SIM_MODELS)
    cfg.helper = None
    cfg.ramp.min_anchor_n = 10
    cfg.bootstrap_resamples = 200
    cfg.conformal.cal_size = 200
    return cfg


def simulate_run(out_dir: str | Path, n_claims: int = 800, n_anchors: int = 400, seed: int = 42,
                 cfg: TrixConfig | None = None, progress: bool = False) -> tuple[TrixConfig, RunData, object]:
    cfg = cfg or sim_config()
    world = SimWorld(SIM_MODELS, cfg.generator, seed=seed)
    from trix.backends import build_backends

    backends = build_backends(cfg, world=world)
    out = Path(out_dir)
    calib, cal_metrics = build_calibration(cfg, out / "anchors", n=n_anchors, seed=seed, world=world, progress=progress)
    claims = world.make_claims(n_claims)
    data = collect_claims(cfg, claims, out / "run", backends, mutator=SimMutator(world), validator=SimValidator(),
                          progress=progress)
    write_json(out / "anchors" / "metrics.json", cal_metrics)
    return cfg, data, calib


def demo(out_dir: str | Path = "runs/sim_demo", n_claims: int = 800, n_anchors: int = 400, seed: int = 42,
         ablations: bool = True) -> dict:
    out = Path(out_dir)
    cfg, data, calib = simulate_run(out, n_claims, n_anchors, seed)
    results = evaluate(cfg, data, calib, out / "eval", seeds=cfg.seeds)
    summary = {"evaluation": results,
               "conformal": conformal_experiment(cfg, data, calib, cfg.seeds[0], out / "eval"),
               "taxonomy": error_taxonomy(cfg, data, calib, cfg.seeds[0], out_dir=out / "eval"),
               "mutations": mutation_stats(data)}
    if ablations:
        summary["ablations"] = run_ablations(cfg, data, calib, out / "eval", seeds=cfg.seeds[:1])
    write_json(out / "eval" / "summary.json", summary)
    return summary
