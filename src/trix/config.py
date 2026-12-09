"""Typed configuration loaded from YAML (see ``configs/default.yaml``)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

ALL_FAMILIES = [
    "neutral",
    "synonym_lexical",
    "synonym_inversion",
    "negation",
    "contrary",
    "entailment",
    "reverse_question",
    "hedging",
    "reasoning",
    "context",
]


@dataclass
class ModelSpec:
    name: str  # short name used everywhere (e.g. "llama")
    kind: str  # hf | vllm | openai | sim
    model_id: str = ""
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrixLConfig:
    families: list[str] = field(default_factory=lambda: list(ALL_FAMILIES))
    method: str = "median_polish"  # median_polish | huber
    use_delta: bool = True  # family x model term
    standardize: bool = True  # divide each family by its robust scale
    max_iter: int = 100
    tol: float = 1e-6
    n_paraphrases: int = 2
    max_context_drops: int = 3
    reasoning_generate: bool = False  # generate a chain before forcing the answer
    entity_first_token: bool = False  # score answers by their first token only
    verify_per_family: int = 2  # mutated statements used per verify family


@dataclass
class RampConfig:
    relations: list[str] = field(default_factory=lambda: ["EQ", "NEG", "CON", "ENT"])
    per_type: int = 3
    polarities: list[str] = field(default_factory=lambda: ["pos", "neg"])
    include_base: bool = True
    prior_false: float = 0.3
    rho: float = 0.5  # P(contrary true | claim false)
    rho_ent: float = 0.5  # P(weaker claim true | claim false)
    relation_noise: float = 0.02
    y_eps: float = 1e-3
    nli_model: str = "microsoft/deberta-large-mnli"
    nli_enabled: bool = True
    nli_threshold: float = 0.5
    calibrate: bool = True
    con_as_neg: bool = False
    self_only: bool = False
    min_anchor_n: int = 20
    uncalibrated_strength: float = 3.0
    mutation_temperature: float = 0.7


@dataclass
class FusionConfig:
    features: list[str] = field(
        default_factory=lambda: ["energy", "self_excess", "alpha", "ramp_logit_pfalse", "incoherence"]
    )
    train_frac: float = 0.05
    l2: float = 1.0


@dataclass
class ConformalConfig:
    cal_size: int = 500
    test_size: int = 2000
    alphas: list[float] = field(default_factory=lambda: [0.10, 0.05, 0.02, 0.01])
    mode: str = "selective"  # selective (LTT, high-probability) | joint (CRC, expectation)
    delta: float = 0.1


@dataclass
class ReasonConfig:
    p_false_high: float = 0.8
    incoherence_low_q: float = 0.5  # quantile of the scored pool
    incoherence_high_q: float = 0.7
    self_excess_high: float = 2.0
    context_share_high: float = 0.5


@dataclass
class TrixConfig:
    models: list[ModelSpec] = field(default_factory=list)
    generator: str = ""
    scorers: list[str] = field(default_factory=list)
    verifiers: list[str] = field(default_factory=list)
    helper: Optional[str] = None  # LLM used for claims, paraphrases, mutations
    trixl: TrixLConfig = field(default_factory=TrixLConfig)
    ramp: RampConfig = field(default_factory=RampConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    conformal: ConformalConfig = field(default_factory=ConformalConfig)
    reasons: ReasonConfig = field(default_factory=ReasonConfig)
    seeds: list[int] = field(default_factory=lambda: [42, 123, 456])
    bootstrap_resamples: int = 1000
    batch_size: int = 16

    def model(self, name: str) -> ModelSpec:
        for m in self.models:
            if m.name == name:
                return m
        raise KeyError(f"model {name!r} not in config")

    def to_dict(self) -> dict:
        return asdict(self)


def _build(cls, data: dict | None):
    data = data or {}
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        val = data[f.name]
        ftype = f.type if isinstance(f.type, type) else None
        sub = {
            "trixl": TrixLConfig,
            "ramp": RampConfig,
            "fusion": FusionConfig,
            "conformal": ConformalConfig,
            "reasons": ReasonConfig,
        }.get(f.name)
        if sub is not None:
            val = _build(sub, val)
        elif f.name == "models":
            val = [ModelSpec(**m) for m in val]
        elif ftype is not None and is_dataclass(ftype):
            val = _build(ftype, val)
        kwargs[f.name] = val
    return cls(**kwargs)


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> TrixConfig:
    data: dict = {}
    if path:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if overrides:
        data = _deep_merge(data, overrides)
    return _build(TrixConfig, data)


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out
