"""Wilson confidence intervals and optional jsonl result rows for the eval suite."""
from __future__ import annotations

import json
import math
import os


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k/n (z=1.96 ~ 95%), clamped to [0, 1]."""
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


def emit_result(jsonl_path: str | None, **fields) -> None:
    """Append one JSON row to jsonl_path; no-op when it is unset."""
    if not jsonl_path:
        return
    d = os.path.dirname(jsonl_path)
    if d:
        os.makedirs(d, exist_ok=True)
    fields.setdefault("job_id", os.environ.get("SLURM_JOB_ID", ""))
    fields.setdefault("commit", os.environ.get("GIT_COMMIT", ""))
    with open(jsonl_path, "a") as f:
        f.write(json.dumps(fields, default=str) + "\n")
