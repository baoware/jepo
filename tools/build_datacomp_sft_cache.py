"""Cache a small DataComp subset for SFT, without images from the eval sets."""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.phash import Blocklist                                     # noqa: E402
from src.datasets import build_datacomp_sft_cache                   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out_dir", default="data/datacomp_sft")
    ap.add_argument("--blocklist", default="assets/eval_phash_blocklist.txt")
    ap.add_argument("--threshold", type=int, default=5)
    ap.add_argument("--n", type=int, default=80000,
                    help="number of images to keep")
    ap.add_argument("--shards_dir", default=None,
                    help="glob dir of DataComp .tar shards "
                    "(default data/datacomp_small_dataset/shards)")
    args = ap.parse_args()

    # hashes of the eval images
    bl = Blocklist.load(args.blocklist, threshold=args.threshold)
    os.makedirs(args.out_dir, exist_ok=True)

    # download, filter, save
    build_datacomp_sft_cache(args.out_dir, bl, n=args.n,
                             shards_dir=args.shards_dir)


if __name__ == "__main__":
    main()
