#!/usr/bin/env python3
"""Threaded check that no training image dHash-collides with the eval blocklist; patches logs/leakage_audit.json."""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.phash import Blocklist, dhash  # noqa: E402

CAULDRON_IMG = "data/cauldron_sft/img"
PLM_ROOT = "data/plm_images"
# preference image roots are optional; missing ones are skipped
MM_RLHF_ROOT = "data/mm_rlhf"
MMPR_ROOT = "data/mmpr_v1_2/images"
OMNI_ROOT = "data/omni_align_dpo/images"
BLOCKLIST = "assets/eval_phash_blocklist.txt"
OUT = "logs/leakage_audit.json"
THRESHOLD = 5
WORKERS = 8                       # benchmarked sweet spot on one pinned core


def main() -> int:
    t0 = time.time()
    if not os.path.exists(BLOCKLIST):
        print(f"NO_BLOCKLIST: {BLOCKLIST}", flush=True)
        return 2
    bl = Blocklist.load(BLOCKLIST, threshold=THRESHOLD)

    paths = sorted(glob.glob(os.path.join(CAULDRON_IMG, "*.jpg")))
    paths += sorted(glob.glob(os.path.join(PLM_ROOT, "**", "*.jpg"),
                              recursive=True))
    for root in (MM_RLHF_ROOT, MMPR_ROOT, OMNI_ROOT):
        if os.path.isdir(root):
            paths += sorted(glob.glob(os.path.join(root, "**", "*.jpg"),
                                      recursive=True))
            paths += sorted(glob.glob(os.path.join(root, "**", "*.png"),
                                      recursive=True))
    n = len(paths)
    print(f"blocklist={len(bl)} sig={bl.signature()} threshold={THRESHOLD} "
          f"images={n} workers={WORKERS}", flush=True)

    def work(p):
        try:
            return bl.collides(dhash(Image.open(p).convert("RGB")))
        except Exception:
            return None

    collisions, checked, errors = [], 0, 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for i, (p, hit) in enumerate(zip(paths, ex.map(work, paths)), 1):
            if hit is None:
                errors += 1
            else:
                checked += 1
                if hit:
                    collisions.append(p)
            if i % 25000 == 0:
                el = time.time() - t0
                print(f"  {i}/{n}  {i / el:.0f} img/s  {el / 60:.1f}m  "
                      f"collisions={len(collisions)} errors={errors}",
                      flush=True)

    fw = {"status": "OK", "blocklist": len(bl),
          "blocklist_signature": bl.signature(), "threshold": THRESHOLD,
          "checked": checked, "collisions": len(collisions),
          "sample_collisions": sorted(collisions)[:10],
          "errors": errors, "workers": WORKERS,
          "elapsed_sec": round(time.time() - t0, 1),
          "roots": [CAULDRON_IMG, PLM_ROOT, MM_RLHF_ROOT, MMPR_ROOT, OMNI_ROOT],
          "note": "I/O-threaded standalone verify; hashing/collision logic "
                  "identical to leakage_audit.py --phash_verify. Post-2026-05-21 "
                  "the union covers Cauldron/PLM (SFT) + MM-RLHF/MMPR/OmniAlign-V "
                  "(preference)."}
    risk = "NONE" if fw["collisions"] == 0 else "CONTAMINATED"
    ev = (f"dHash firewall: {fw['collisions']} collisions / {fw['checked']} "
          f"materialized training images vs {fw['blocklist']} eval pHashes "
          f"(threshold {fw['threshold']}). 0 == clean by dataset; >0 => the "
          f"Cauldron cache predates the blocklist, rebuild it.")
    verdict = {"benchmark": "ALL-eval (perceptual hash)",
               "shared_corpus": "image pixels (dHash)",
               "risk": risk, "evidence": ev}

    with open(OUT) as f:
        d = json.load(f)
    d["phash_firewall"] = fw
    vs = [r for r in d.get("verdicts", [])
          if r.get("benchmark") != verdict["benchmark"]]
    vs.append(verdict)
    d["verdicts"] = vs
    tmp = OUT + ".part"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=2)
    os.replace(tmp, OUT)

    print(f"\nDONE risk={risk} collisions={fw['collisions']} "
          f"checked={checked} errors={errors} "
          f"elapsed={fw['elapsed_sec']}s -> {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
