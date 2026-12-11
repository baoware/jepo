"""pairwise_stats: default 5-tuple matches the reference expression exactly; return_ci[:5] equals it."""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.eval_safety import pairwise_stats, PairwiseStats  # noqa: E402


def _legacy(sim_win, sim_lose):
    margin = sim_win - sim_lose
    return (
        (margin > 0).float().mean().item(),
        margin.mean().item(),
        sim_win.mean().item(),
        sim_lose.mean().item(),
        (margin <= 0).float().mean().item(),
    )


def test_default_path_bit_identical():
    torch.manual_seed(0)
    for n in (1, 2, 31, 257, 2048):
        a = torch.randn(n)
        b = torch.randn(n)
        assert pairwise_stats(a, b) == _legacy(a, b)


def test_legacy_five_var_unpack_still_works():
    a, b = torch.randn(64), torch.randn(64)
    pref, mm, mw, ml, viol = pairwise_stats(a, b)
    assert (pref, mm, mw, ml, viol) == _legacy(a, b)


def test_return_ci_first_five_equal_legacy_and_bracket():
    torch.manual_seed(1)
    a, b = torch.randn(513), torch.randn(513)
    ps = pairwise_stats(a, b, return_ci=True)
    assert isinstance(ps, PairwiseStats)
    assert tuple(ps[:5]) == _legacy(a, b)
    assert ps.n == 513 and 0 <= ps.k <= ps.n
    assert ps.ci_low <= ps.pref_acc <= ps.ci_high
