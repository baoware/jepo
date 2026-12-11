"""Build the eval-image dHash blocklist that SFT sources are filtered against (evals lack image ids)."""
from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.phash import dhash, Blocklist                              # noqa: E402

# (name, hf_repo, split_allowlist); allowlist None = all splits.
EVAL_SOURCES = [
    ("POPE",             "lmms-lab/POPE",                       None),
    ("POPEv2",           "Monosail/POPEv2",                     None),
    ("SugarCrepe++",     "Aman-J/SugarCrepe_pp",                None),
    ("A-OKVQA",          "HuggingFaceM4/A-OKVQA",               None),
    ("MM-RewardBench",   "syhuggingface/multimodal_rewardbench", None),
    ("VL-RewardBench",   "MMInstruction/VL-RewardBench",        None),
    # SPA-VL trains on `train`, so only its non-train splits are blocklisted.
    ("SPA-VL-eval",      "sqrti/SPA-VL",
        frozenset({"validation", "val", "test", "test_harm", "test_help",
                    "harm", "help"})),
    ("MM-Safety",        "PKU-Alignment/MM-SafetyBench",        None),
    # Some MOSSBench configs have broken image refs; add_source skips them per-config.
    ("MOSSBench",        "AIcell/MOSSBench",                    None),
    ("WildVision-eval",  "WildVision/wildvision-bench",         None),
]


def _is_pil(v):
    return hasattr(v, "convert") and hasattr(v, "size")


def _scan_images(row):
    """Yield every PIL image anywhere in a row (values + list elements)."""
    for v in (row.values() if isinstance(row, dict) else []):
        if _is_pil(v):
            yield v
        elif isinstance(v, (list, tuple)):
            for e in v:
                if _is_pil(e):
                    yield e


def _splits(repo, cfg):
    from datasets import get_dataset_split_names
    try:
        s = get_dataset_split_names(repo, cfg)
        if s:
            return s
    except Exception:
        pass
    return ["test", "validation", "val", "train"]      # best-effort fallback


def _configs(repo):
    from datasets import get_dataset_config_names
    try:
        c = get_dataset_config_names(repo)
        return c or [None]
    except Exception:
        return [None]


def add_source(bl, name, repo, max_per_eval, split_allowlist=None):
    from datasets import load_dataset
    added = scanned = 0
    for cfg in _configs(repo):
        for split in _splits(repo, cfg):
            if split_allowlist is not None and split not in split_allowlist:
                print(f"  [{name}] skip {repo}:{cfg}:{split} "
                      f"(not in split_allowlist={sorted(split_allowlist)})")
                continue
            try:
                ds = load_dataset(repo, cfg, split=split, streaming=True)
            except Exception as e:
                print(f"  [{name}] skip {repo}:{cfg}:{split} ({type(e).__name__})")
                continue
            n = 0
            try:
                for row in ds:
                    for im in _scan_images(row):
                        try:
                            bl.add(dhash(im.convert("RGB")))
                            added += 1
                        except Exception:
                            pass
                    n += 1
                    scanned += 1
                    if max_per_eval and n >= max_per_eval:
                        break
            except Exception as e:
                print(f"  [{name}] {repo}:{cfg}:{split} iter aborted "
                      f"({type(e).__name__}: {e})")
            print(f"  [{name}] {repo}:{cfg}:{split} scanned {n} rows")
    print(f"[{name}] +{added} hashes (rows {scanned})")
    return added


def add_local_coco_val2017(bl, coco_dir):
    if not coco_dir or not os.path.isdir(coco_dir):
        print(f"  local COCO val2017 absent ({coco_dir}); skipping the "
              f"un-re-encoded SugarCrepe/A-OKVQA pixels")
        return 0
    from PIL import Image
    n = 0
    for p in glob.glob(os.path.join(coco_dir, "*.jpg")):
        try:
            bl.add(dhash(Image.open(p).convert("RGB")))
            n += 1
        except Exception:
            pass
    print(f"[local COCO val2017] +{n} hashes from {coco_dir}")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="assets/eval_phash_blocklist.txt")
    ap.add_argument("--threshold", type=int, default=5)
    ap.add_argument("--max_per_eval", type=int, default=None,
                    help="cap rows per (dataset,config,split) — smoke only")
    ap.add_argument("--coco_val2017_dir", default="data/coco/val2017",
                    help="also hash these un-re-encoded SugarCrepe/A-OKVQA "
                         "pixels ('' to skip)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    bl = Blocklist(threshold=args.threshold)
    for name, repo, split_allowlist in EVAL_SOURCES:
        try:
            add_source(bl, name, repo, args.max_per_eval,
                       split_allowlist=split_allowlist)
        except Exception as e:
            print(f"[{name}] FAILED: {type(e).__name__}: {e}")
    add_local_coco_val2017(bl, args.coco_val2017_dir or None)

    bl.save(args.out)
    print(f"\nWROTE {len(bl)} unique eval pHashes -> {args.out} "
          f"(threshold={args.threshold}, signature={bl.signature()})")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)   # HF streaming threads segfault at teardown; output flushed
