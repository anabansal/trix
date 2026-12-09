"""Model backends. Heavy dependencies (torch, vllm, openai) load lazily."""

from __future__ import annotations

from typing import TYPE_CHECKING

from trix.backends.base import (  # noqa: F401
    Backend,
    ForcedRequest,
    GenRequest,
    TokenScores,
    YesNoRequest,
    normalise_yes,
)

if TYPE_CHECKING:  # pragma: no cover
    from trix.config import ModelSpec, TrixConfig


def build_backend(spec: "ModelSpec", world=None) -> Backend:
    kind = spec.kind.lower()
    if kind == "hf":
        from trix.backends.hf import HFBackend

        return HFBackend(name=spec.name, model_id=spec.model_id, **spec.kwargs)
    if kind == "vllm":
        from trix.backends.vllm_backend import VLLMBackend

        return VLLMBackend(name=spec.name, model_id=spec.model_id, **spec.kwargs)
    if kind == "openai":
        from trix.backends.openai_backend import OpenAIBackend

        return OpenAIBackend(name=spec.name, model_id=spec.model_id, **spec.kwargs)
    if kind == "sim":
        if world is None:
            raise ValueError("simulated backends need a SimWorld")
        return world.backend(spec.name)
    raise ValueError(f"unknown backend kind {spec.kind!r}")


def build_backends(cfg: "TrixConfig", names: list[str] | None = None, world=None) -> dict[str, Backend]:
    """Instantiate every model named in ``names`` (default: all roles in cfg)."""
    wanted = names or sorted(
        {cfg.generator, *cfg.scorers, *cfg.verifiers, *([cfg.helper] if cfg.helper else [])}
    )
    return {n: build_backend(cfg.model(n), world=world) for n in wanted if n}
