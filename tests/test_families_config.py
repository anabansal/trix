from pathlib import Path

from trix.config import load_config
from trix.families import ORIGINAL_PROMPT_ID, FamilyBuilder
from trix.types import Claim, Mutation

ROOT = Path(__file__).resolve().parents[1]


def test_configs_load():
    for name in ("default.yaml", "single_gpu_hf.yaml", "closed_generator.yaml"):
        cfg = load_config(ROOT / "configs" / name)
        assert cfg.generator in {m.name for m in cfg.models}
        assert set(cfg.scorers) <= {m.name for m in cfg.models}


def test_family_builder_directions():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    claim = Claim("c1", "i1", "Where was Einstein born?", "Ulm", "Einstein was born in Ulm.", "llama",
                  context=["Einstein was born in Ulm, Germany.", "He moved to Munich."],
                  meta={"paraphrases": ["In which city was Einstein born?"],
                        "reverse": {"question": "Which physicist was born in Ulm in 1879?", "answer": "Einstein"}})
    muts = [
        Mutation("m1", "c1", "EQ", "Einstein's birthplace was Ulm.", valid=True, meta={"subtype": "lexical"}),
        Mutation("m2", "c1", "EQ", "Ulm is the city where Einstein was born.", valid=True, meta={"subtype": "inversion"}),
        Mutation("m3", "c1", "NEG", "Einstein was not born in Ulm.", valid=True),
        Mutation("m4", "c1", "CON", "Einstein was born in Munich.", valid=True),
        Mutation("m5", "c1", "ENT", "Einstein was born in Germany.", valid=True),
        Mutation("m6", "c1", "NEG", "bad", valid=False),
    ]
    prompts = FamilyBuilder(cfg.trixl).build(claim, muts)
    by_fam = {}
    for p in prompts:
        by_fam.setdefault(p.family, []).append(p)
    assert any(p.prompt_id == ORIGINAL_PROMPT_ID and p.is_original for p in prompts)
    assert by_fam["negation"][0].support_on == "no" and len(by_fam["negation"]) == 1
    assert by_fam["contrary"][0].support_on == "no"
    assert by_fam["entailment"][0].support_on == "yes"
    assert by_fam["reverse_question"][0].target == "Einstein"
    assert {p.prompt_id for p in by_fam["context"]} >= {"context/full", "context/drop0"}
