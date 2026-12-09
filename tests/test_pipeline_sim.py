"""End-to-end smoke test on the synthetic world (CPU, no models)."""

from trix.experiments.evaluate import FUSED, evaluate_once, method_metrics
from trix.experiments.io import RunData
from trix.experiments.risk import conformal_experiment, mutation_stats
from trix.experiments.simulate import sim_config, simulate_run


def test_simulated_end_to_end(tmp_path):
    cfg = sim_config()
    cfg.seeds = [42]
    cfg, data, calib = simulate_run(tmp_path, n_claims=300, n_anchors=200, seed=1, cfg=cfg)

    # Files round-trip.
    back = RunData.load(tmp_path / "run")
    assert len(back.claims) == len(data.claims) and len(back.cells) == len(data.cells)

    out = evaluate_once(cfg, data, calib, seed=42)
    for m in (FUSED, "TRIX-L", "RAMP"):
        assert m in out.scores
    fused = method_metrics(out, FUSED)["auroc"]
    assert fused > 0.75, fused

    stats = mutation_stats(data)
    assert 0.05 < stats["rejected_share"] < 0.35

    rows = conformal_experiment(cfg, data, calib, seed=42)
    assert rows and all(0.0 <= r["coverage"] <= 1.0 for r in rows)


def test_closed_generator_has_no_self_excess(tmp_path):
    cfg = sim_config()
    cfg.seeds = [42]
    cfg.scorers = ["qwen", "mistral", "gemma"]  # generator llama is "closed"
    cfg, data, calib = simulate_run(tmp_path, n_claims=120, n_anchors=80, seed=2, cfg=cfg)
    out = evaluate_once(cfg, data, calib, seed=42)
    import math

    assert all(math.isnan(t.self_excess) for t in out.instruments.trixl.values())
