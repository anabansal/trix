"""A collected run on disk:

    runs/<name>/
      config.yaml        config used for collection
      claims.jsonl       Claim records (with labels)
      mutations.jsonl    Mutation records (with validity)
      cells.jsonl        TRIX-L cells s(c, p, m)
      obs.jsonl          RAMP verifier observations
      baselines.jsonl    {method, claim_id, score}
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from trix.config import TrixConfig
from trix.types import Cell, Claim, Mutation, VerifyObs
from trix.utils import read_jsonl, write_jsonl


@dataclass
class RunData:
    claims: list[Claim]
    mutations: list[Mutation] = field(default_factory=list)
    cells: list[Cell] = field(default_factory=list)
    obs: list[VerifyObs] = field(default_factory=list)
    baselines: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def valid_mutations(self) -> set[str]:
        return {m.mutation_id for m in self.mutations if m.valid is not False}

    @property
    def generators(self) -> dict[str, str]:
        return {c.claim_id: c.generator for c in self.claims}

    def save(self, directory: str | Path, cfg: TrixConfig | None = None) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        write_jsonl(d / "claims.jsonl", (c.to_dict() for c in self.claims))
        write_jsonl(d / "mutations.jsonl", (m.to_dict() for m in self.mutations))
        write_jsonl(d / "cells.jsonl", (c.to_dict() for c in self.cells))
        write_jsonl(d / "obs.jsonl", (o.to_dict() for o in self.obs))
        write_jsonl(
            d / "baselines.jsonl",
            ({"method": m, "claim_id": cid, "score": s} for m, sc in self.baselines.items() for cid, s in sc.items()),
        )
        if cfg is not None:
            (d / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "RunData":
        d = Path(directory)

        def rows(name):
            p = d / name
            return list(read_jsonl(p)) if p.exists() else []

        baselines: dict[str, dict[str, float]] = defaultdict(dict)
        for r in rows("baselines.jsonl"):
            baselines[r["method"]][r["claim_id"]] = float(r["score"])
        return cls(
            claims=[Claim.from_dict(r) for r in rows("claims.jsonl")],
            mutations=[Mutation.from_dict(r) for r in rows("mutations.jsonl")],
            cells=[Cell.from_dict(r) for r in rows("cells.jsonl")],
            obs=[VerifyObs.from_dict(r) for r in rows("obs.jsonl")],
            baselines=dict(baselines),
        )

    def merge(self, other: "RunData") -> "RunData":
        """Concatenate runs (e.g. leave-one-generator-out collections)."""
        bl = {k: dict(v) for k, v in self.baselines.items()}
        for k, v in other.baselines.items():
            bl.setdefault(k, {}).update(v)
        return RunData(self.claims + other.claims, self.mutations + other.mutations, self.cells + other.cells,
                       self.obs + other.obs, bl)
