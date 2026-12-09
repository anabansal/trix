import numpy as np

from trix.trix_l import InteractionDecomposer, score_all
from trix.trix_l.tokens import median_polish_2d
from trix.types import Cell

FAMILIES = {"p0": "neutral", "p1": "neutral", "p2": "negation", "p3": "contrary"}
MODELS = ["a", "b", "c"]


def _additive_cells(n_claims=60, seed=0, interaction_claim=None, size=4.0):
    rng = np.random.default_rng(seed)
    alpha = rng.normal(0, 1, n_claims)
    beta = {"p0": 0.0, "p1": -0.4, "p2": 0.7, "p3": -0.2}
    gamma = {"a": 0.3, "b": -0.5, "c": 0.1}
    delta = {("negation", "b"): -1.5}  # "model b is bad at negation"
    cells = []
    for i in range(n_claims):
        for p, f in FAMILIES.items():
            for m in MODELS:
                s = 1.0 + alpha[i] + beta[p] + gamma[m] + delta.get((f, m), 0.0) + rng.normal(0, 0.05)
                if interaction_claim == i and m == "a" and p == "p0":
                    s += size  # only the "generator" on the original prompt believes it
                cells.append(Cell(f"c{i}", p, f, m, float(s)))
    return cells


def test_family_model_bias_is_absorbed_by_delta():
    cells = _additive_cells()
    dec = InteractionDecomposer(standardize=False)
    model = dec.fit(cells)
    res = dec.transform(model, cells)
    resid = np.concatenate([r.residuals for r in res.values()])
    # Purely additive data (incl. the negation x model bias) leaves tiny residuals.
    assert np.median(np.abs(resid)) < 0.1
    assert model.delta["negation||b"] < -1.0


def test_interaction_claim_has_highest_energy_and_self_excess():
    cells = _additive_cells(interaction_claim=7)
    dec = InteractionDecomposer(standardize=False)
    model = dec.fit(cells)
    scores = score_all(dec.transform(model, cells), model, {f"c{i}": "a" for i in range(60)})
    top = max(scores.values(), key=lambda s: s.energy)
    assert top.claim_id == "c7"
    assert scores["c7"].self_excess > 5
    assert scores["c7"].family_profile["neutral"] > 0.9


def test_rare_claim_is_absorbed_by_alpha():
    cells = _additive_cells()
    # A "rare but correct" claim: uniformly low everywhere.
    rare = [Cell("rare", c.prompt_id, c.family, c.model, c.support - 5.0) for c in cells if c.claim_id == "c0"]
    dec = InteractionDecomposer(standardize=False)
    model = dec.fit(cells)
    scores = score_all(dec.transform(model, cells + rare), model, {})
    assert scores["rare"].alpha < scores["c0"].alpha - 4
    assert scores["rare"].energy < 3


def test_huber_method_runs():
    cells = _additive_cells(interaction_claim=3)
    dec = InteractionDecomposer(method="huber")
    model = dec.fit(cells)
    scores = score_all(dec.transform(model, cells), model, {"c3": "a"})
    assert max(scores.values(), key=lambda s: s.energy).claim_id == "c3"


def test_median_polish_2d_recovers_outlier():
    x = np.add.outer(np.arange(5.0), np.arange(4.0))
    x[2, 1] += 10
    _, _, r, _ = median_polish_2d(x)
    assert np.unravel_index(np.argmax(np.abs(r)), r.shape) == (2, 1)
