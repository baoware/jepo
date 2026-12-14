"""Download The Cauldron and cache it for SFT, without images from the eval sets."""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.phash import Blocklist                                     # noqa: E402
from src.datasets import (build_cauldron_sft_cache,                 # noqa: E402
                          CAULDRON_SPINE_CONFIGS, CAULDRON_DESCR_CONFIGS,
                          CAULDRON_OCR_CONFIGS)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out_dir", default="data/cauldron_sft")
    ap.add_argument("--blocklist", default="assets/eval_phash_blocklist.txt")
    ap.add_argument("--threshold", type=int, default=5)
    ap.add_argument("--bucket", choices=["spine", "descr", "ocr", "both"],
                    default="both")
    ap.add_argument("--max_per_config", type=int, default=None,
                    help="cap kept records per config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fraction", type=float, default=0.2,
                    help="held(eval) fraction of the content-hash split")
    args = ap.parse_args()

    # hashes of the eval images
    bl = Blocklist.load(args.blocklist, threshold=args.threshold)
    os.makedirs(args.out_dir, exist_ok=True)

    # pick buckets: general VQA, descriptions, reading text
    todo = ([("spine", CAULDRON_SPINE_CONFIGS)] if args.bucket in
            ("spine", "both") else [])
    todo += ([("descr", CAULDRON_DESCR_CONFIGS)] if args.bucket in
             ("descr", "both") else [])
    todo += ([("ocr", CAULDRON_OCR_CONFIGS)] if args.bucket == "ocr" else [])
    for bucket, configs in todo:
        print(f"\n=== building bucket '{bucket}' from {list(configs)} ===")
        build_cauldron_sft_cache(
            args.out_dir, bl, configs=configs, bucket=bucket,
            max_per_config=args.max_per_config, seed=args.seed,
            fraction=args.fraction)


if __name__ == "__main__":
    main()
    # streaming datasets can crash on exit, so quit directly
    sys.stdout.flush()
    os._exit(0)
