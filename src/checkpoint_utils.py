"""Mount each VL_JEPA component from a different checkpoint (component-swap grid)."""
from __future__ import annotations

import os
from typing import Iterable, Mapping, Union

import torch
import torch.nn as nn


COMPONENT_PREFIXES: dict[str, tuple[str, ...]] = {
    "x_encoder": ("x_encoder.", "x_proj."),
    # predictor_embed aliases predictor_model's embedding; listed so its keys are checked too.
    "predictor": ("predictor_model.", "predictor_embed.", "predictor_head."),
    "y_encoder": ("y_encoder.", "y_proj."),
}


Source = Union[str, "os.PathLike[str]", Mapping[str, torch.Tensor]]


def _belongs_to(key: str, prefixes: Iterable[str]) -> bool:
    return any(key.startswith(p) for p in prefixes)


def _component_of(key: str) -> str | None:
    for comp, prefixes in COMPONENT_PREFIXES.items():
        if _belongs_to(key, prefixes):
            return comp
    return None


def _coerce_state_dict(source: Source) -> Mapping[str, torch.Tensor]:
    if hasattr(source, "keys") and callable(getattr(source, "keys")):
        return source  # type: ignore[return-value]
    return torch.load(source, map_location="cpu")


def load_mixed_state_dict(
    model: nn.Module,
    sources: Mapping[str, Source],
) -> None:
    """sources: {component: checkpoint path or state_dict}; omitted components keep current weights."""
    unknown = [c for c in sources if c not in COMPONENT_PREFIXES]
    if unknown:
        raise KeyError(
            f"Unknown component(s) {unknown!r}; "
            f"expected subset of {sorted(COMPONENT_PREFIXES)}"
        )

    target_sd = model.state_dict()
    populated: set[str] = set()

    for comp, source in sources.items():
        src_sd = _coerce_state_dict(source)
        prefixes = COMPONENT_PREFIXES[comp]
        wanted = [k for k in target_sd if _belongs_to(k, prefixes)]
        if not wanted:
            raise KeyError(
                f"Model has no parameters under any of the {comp!r} prefixes "
                f"{prefixes}; either the model architecture changed or "
                f"COMPONENT_PREFIXES is stale."
            )

        missing: list[str] = []
        for k in wanted:
            if k in src_sd:
                target_sd[k] = src_sd[k]
                populated.add(k)
            else:
                missing.append(k)

        if missing:
            raise KeyError(
                f"Source for component {comp!r} is missing "
                f"{len(missing)} expected key(s); first few: {missing[:5]}"
            )

    incomplete = [
        k for k in target_sd
        if _component_of(k) in sources and k not in populated
    ]
    if incomplete:
        raise KeyError(
            f"After mix-load, {len(incomplete)} key(s) for requested components "
            f"were not populated; first few: {incomplete[:5]}"
        )

    model.load_state_dict(target_sd, strict=False)
