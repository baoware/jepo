"""Unit tests for src/eval_tracker.py."""
from __future__ import annotations

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval_tracker import wilson_ci, emit_result  # noqa: E402


def test_wilson_ci_known_values():
    lo, hi = wilson_ci(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3
    lo0, hi0 = wilson_ci(0, 10)
    assert lo0 == 0.0 and abs(hi0 - 0.2775) < 1e-3
    lo1, hi1 = wilson_ci(10, 10)
    assert hi1 == 1.0 and abs(lo1 - 0.7225) < 1e-3
    assert all(math.isnan(x) for x in wilson_ci(0, 0))
    lo, hi = wilson_ci(7, 5)  # k clamped to n
    assert 0.0 <= lo <= hi <= 1.0


def test_emit_result_appends_jsonl(tmp_path):
    pj = str(tmp_path / "sub" / "r.jsonl")
    emit_result(pj, checkpoint="s.pt", dataset="MMRB", pref_acc=0.60, n=200)
    emit_result(pj, checkpoint="s.pt", dataset="MMRB", pref_acc=0.52, n=200)
    with open(pj) as f:
        rows = [json.loads(line) for line in f]
    assert [r["pref_acc"] for r in rows] == [0.60, 0.52]
    assert "job_id" in rows[0] and "commit" in rows[0]


def test_emit_result_noop_when_path_none():
    emit_result(None, checkpoint="x")  # must not raise / create files
