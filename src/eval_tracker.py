"""Confidence intervals and jsonl output for the evals."""
from __future__ import annotations

import json
import math
import os


# 95% Wilson interval for k out of n, with p = k / n
# (p + z^2/2n +- z * sqrt(p(1-p)/n + z^2/4n^2)) / (1 + z^2/n)
def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    k = max(0, min(int(k), int(n)))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (k / n + z2 / (2 * n)) / denom
    half = (z / denom) * math.sqrt((k / n) * (1 - k / n) / n + z2 / (4 * n * n))
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return (lo, hi)


# append one row, does nothing without a path
def emit_result(jsonl_path: str | None, **fields) -> None:
    if not jsonl_path:
        return
    d = os.path.dirname(jsonl_path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(jsonl_path, "a") as f:
        f.write(json.dumps(fields, default=str) + "\n")
