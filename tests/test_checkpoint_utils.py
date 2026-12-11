"""Unit tests for src/checkpoint_utils.py."""
from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.checkpoint_utils import COMPONENT_PREFIXES, load_mixed_state_dict


class _MockVLJepa(nn.Module):
    """Stand-in with VL_JEPA's top-level attribute names, so state-dict prefixes match."""

    def __init__(self) -> None:
        super().__init__()
        self.x_encoder = nn.Linear(4, 4)
        self.x_proj = nn.Linear(4, 4)
        self.predictor_model = nn.Linear(4, 4)
        self.predictor_embed = nn.Embedding(8, 4)
        self.predictor_head = nn.Linear(4, 4)
        self.y_encoder = nn.Linear(4, 4)
        self.y_proj = nn.Linear(4, 4)


def _with_constant(value: float) -> _MockVLJepa:
    m = _MockVLJepa()
    with torch.no_grad():
        for p in m.parameters():
            p.fill_(value)
    return m


def _assert_component_value(model: _MockVLJepa, component: str, value: float) -> None:
    prefixes = COMPONENT_PREFIXES[component]
    matched = False
    for name, param in model.named_parameters():
        if any(name.startswith(p) for p in prefixes):
            matched = True
            assert torch.all(param == value), (
                f"{name} has value {param.flatten()[0].item()}, expected {value}"
            )
    assert matched, f"No parameters matched prefixes {prefixes} for {component!r}"


def test_three_way_swap(tmp_path):
    """Each component pulled from a different source; verify each region."""
    a, b, c = _with_constant(1.0), _with_constant(2.0), _with_constant(3.0)
    pa, pb, pc = tmp_path / "a.pt", tmp_path / "b.pt", tmp_path / "c.pt"
    torch.save(a.state_dict(), pa)
    torch.save(b.state_dict(), pb)
    torch.save(c.state_dict(), pc)

    target = _with_constant(0.0)
    load_mixed_state_dict(target, sources={
        "x_encoder": str(pa),
        "predictor": str(pb),
        "y_encoder": str(pc),
    })

    _assert_component_value(target, "x_encoder", 1.0)
    _assert_component_value(target, "predictor", 2.0)
    _assert_component_value(target, "y_encoder", 3.0)


def test_omitted_component_keeps_current_weights(tmp_path):
    """Components not in `sources` should retain whatever was in the model."""
    a = _with_constant(7.0)
    pa = tmp_path / "a.pt"
    torch.save(a.state_dict(), pa)

    target = _with_constant(0.0)
    load_mixed_state_dict(target, sources={"predictor": str(pa)})

    _assert_component_value(target, "predictor", 7.0)
    _assert_component_value(target, "x_encoder", 0.0)
    _assert_component_value(target, "y_encoder", 0.0)


def test_accepts_in_memory_state_dict():
    """Sources can be pre-loaded state-dicts, not just paths."""
    a = _with_constant(5.0)
    target = _with_constant(0.0)
    load_mixed_state_dict(target, sources={"y_encoder": a.state_dict()})
    _assert_component_value(target, "y_encoder", 5.0)
    _assert_component_value(target, "predictor", 0.0)


def test_unknown_component_raises():
    target = _MockVLJepa()
    with pytest.raises(KeyError, match="Unknown component"):
        load_mixed_state_dict(target, sources={"banana": {}})


def test_strict_missing_key_raises(tmp_path):
    """Source missing a model key for its component raises."""
    a = _with_constant(1.0)
    incomplete = {k: v for k, v in a.state_dict().items() if k != "predictor_head.weight"}
    p = tmp_path / "incomplete.pt"
    torch.save(incomplete, p)

    target = _MockVLJepa()
    with pytest.raises(KeyError, match="missing"):
        load_mixed_state_dict(target, sources={"predictor": str(p)})


def test_source_with_extra_keys_is_ignored(tmp_path):
    """A source state-dict containing keys for other components is ignored."""
    full = _with_constant(4.0).state_dict()
    p = tmp_path / "full.pt"
    torch.save(full, p)

    target = _with_constant(0.0)
    load_mixed_state_dict(target, sources={"predictor": str(p)})

    _assert_component_value(target, "predictor", 4.0)
    _assert_component_value(target, "x_encoder", 0.0)
    _assert_component_value(target, "y_encoder", 0.0)
