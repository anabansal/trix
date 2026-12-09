import numpy as np

from trix.ramp import (
    Calibration,
    RampInference,
    UncalibratedLikelihood,
    known_t,
    negation_count,
    p_t_true,
)
from trix.ramp.calibration import fit_beta
from trix.ramp.validate import MutationValidator
from trix.nli import LexicalNLI
from trix.types import Mutation, VerifyObs


def obs(cid, mid, rel, model, pol, y):
    return VerifyObs(cid, mid, rel, model, pol, y)


def test_relation_constraints():
    assert p_t_true("EQ", True) == 1.0 and p_t_true("EQ", False) == 0.0
    assert p_t_true("NEG", True) == 0.0
    assert p_t_true("CON", True) == 0.0 and p_t_true("CON", False, rho=0.4) == 0.4
    assert p_t_true("ENT", True) == 1.0 and p_t_true("ENT", False, rho_ent=0.3) == 0.3
    assert p_t_true("CON", False, con_as_neg=True) == 1.0
    assert known_t("CON", False) is None and known_t("ENT", True) is True


def test_posterior_direction():
    inf = RampInference(UncalibratedLikelihood(), prior_false=0.5)
    supported = [obs("c", "m1", "EQ", "a", "pos", 0.95), obs("c", "m2", "NEG", "a", "pos", 0.05),
                 obs("c", "m1", "EQ", "a", "neg", 0.05)]
    refuted = [obs("d", "m1", "EQ", "a", "pos", 0.05), obs("d", "m2", "NEG", "a", "pos", 0.95)]
    assert inf.infer("c", supported).p_false < 0.1
    assert inf.infer("d", refuted).p_false > 0.9


def test_contrary_no_is_weak_evidence():
    inf = RampInference(UncalibratedLikelihood(), prior_false=0.5, rho=0.5)
    weak = inf.infer("c", [obs("c", "m", "CON", "a", "pos", 0.05)]).p_false
    strong = inf.infer("c", [obs("c", "m", "NEG", "a", "pos", 0.05)]).p_false
    assert strong < weak < 0.5


def test_incoherence_higher_for_contradictory_answers():
    inf = RampInference(UncalibratedLikelihood(), prior_false=0.5)
    coherent = [obs("c", "m1", "EQ", "a", "pos", 0.9), obs("c", "m2", "NEG", "a", "pos", 0.1)]
    incoherent = [obs("c", "m1", "EQ", "a", "pos", 0.9), obs("c", "m2", "NEG", "a", "pos", 0.9)]
    assert inf.infer("c", incoherent).incoherence > inf.infer("c", coherent).incoherence


def test_calibration_removes_yes_bias():
    rng = np.random.default_rng(0)
    # A verifier that says "Yes" a lot: y ~ 0.8 when t is false, ~0.97 when true.
    recs = [("v", "EQ", "pos", True, float(np.clip(rng.normal(0.97, 0.02), 0, 1))) for _ in range(200)]
    recs += [("v", "EQ", "pos", False, float(np.clip(rng.normal(0.80, 0.05), 0, 1))) for _ in range(200)]
    cal = Calibration.fit(recs, min_n=20)
    raw = RampInference(UncalibratedLikelihood(), prior_false=0.5)
    calibrated = RampInference(cal, prior_false=0.5)
    o = [obs("c", "m", "EQ", "v", "pos", 0.80)]
    assert raw.infer("c", o).p_false < 0.5  # raw: "Yes" looks like support
    assert calibrated.infer("c", o).p_false > 0.5  # calibrated: 0.80 is this verifier's "no"


def test_calibration_roundtrip(tmp_path):
    recs = [("v", "NEG", "neg", t, y) for t, y in [(True, 0.9)] * 25 + [(False, 0.2)] * 25]
    cal = Calibration.fit(recs, min_n=10)
    cal.save(tmp_path / "c.json")
    back = Calibration.load(tmp_path / "c.json")
    assert abs(back.loglik("v", "NEG", "neg", True, 0.9) - cal.loglik("v", "NEG", "neg", True, 0.9)) < 1e-9


def test_fit_beta_mean():
    ys = np.random.default_rng(1).beta(8, 2, 2000)
    b = fit_beta(ys)
    assert abs(b.a / (b.a + b.b) - 0.8) < 0.03


def test_negation_rules():
    assert negation_count("Einstein was not born in Ulm") == 1
    assert negation_count("It isn't true that he didn't go") == 2
    v = MutationValidator(LexicalNLI())
    base = "Einstein was born in Ulm."
    muts = [
        Mutation("1", "c", "NEG", "Einstein was not born in Ulm."),
        Mutation("2", "c", "NEG", "It is not true that Einstein was not born in Ulm."),
        Mutation("3", "c", "EQ", "Einstein was not born in Ulm."),
    ]
    v.validate(base, muts)
    assert muts[0].valid is True
    assert muts[1].valid is False and muts[1].reject_reason == "double_negation"
    assert muts[2].valid is False and muts[2].reject_reason == "wrong_relation"
