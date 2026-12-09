import numpy as np

from trix.conformal import crc_threshold, evaluate_threshold, ltt_selective_threshold
from trix.eval.metrics import auprc, auroc, ece, fpr_at_tpr, span_prf
from trix.eval.stats import bootstrap_ci, delong_test
from trix.fusion import LogisticFusion


def test_auroc_basic():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auroc([0, 1], [0.5, 0.5]) == 0.5


def test_auprc_and_fpr():
    y = [0, 0, 1, 1]
    assert auprc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert fpr_at_tpr(y, [0.1, 0.2, 0.8, 0.9]) == 0.0


def test_delong_detects_better_scorer():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    good = y + rng.normal(0, 0.5, 600)
    bad = y + rng.normal(0, 2.0, 600)
    a, b, p = delong_test(y, good, bad)
    assert a > b and p < 0.01
    point, lo, hi = bootstrap_ci(auroc, y, good, 200)
    assert lo <= point <= hi


def test_conformal_bounds_on_synthetic_scores():
    rng = np.random.default_rng(1)
    n = 4000
    y = rng.binomial(1, 0.3, n)
    s = np.clip(0.3 * y + rng.normal(0.35, 0.15, n), 0, 1)
    cal, test = slice(0, 2000), slice(2000, None)
    lam = ltt_selective_threshold(s[cal], y[cal], alpha=0.1, delta=0.1)
    ev = evaluate_threshold(s[test], y[test], lam)
    assert ev["achieved_risk"] <= 0.12
    lam_j = crc_threshold(s[cal], y[cal], alpha=0.05)
    assert evaluate_threshold(s[test], y[test], lam_j)["joint_risk"] <= 0.07


def test_fusion_learns_and_handles_nan():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    X = np.c_[y + rng.normal(0, 0.7, 400), rng.normal(0, 1, 400)]
    X[::7, 0] = np.nan
    p = LogisticFusion().fit(X, y).predict_proba(X)
    assert auroc(y, p) > 0.8
    assert 0 <= ece(p, y) < 0.15


def test_span_prf():
    assert span_prf([(0, 10)], [(0, 10)]) == (1.0, 1.0, 1.0)
    p, r, f = span_prf([(0, 10)], [(5, 15)])
    assert p == 0.5 and r == 0.5
