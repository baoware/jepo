"""Cache a small YFCC15M subset for SFT, without images from the eval sets."""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.phash import Blocklist                                     # noqa: E402
from src.datasets import build_yfcc_sft_cache                       # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out_dir", default="data/yfcc_sft")
    ap.add_argument("--blocklist", default="assets/eval_phash_blocklist.txt")
    ap.add_argument("--threshold", type=int, default=5)
    ap.add_argument("--n", type=int, default=80000,
                    help="number of images to keep")
    ap.add_argument("--hub_cache", default=None,
                    help="dir holding datasets--Kaichengalex--YFCC15M "
                    "(default: your Hugging Face cache).")
    args = ap.parse_args()

    # hashes of the eval images
    bl = Blocklist.load(args.blocklist, threshold=args.threshold)
    os.makedirs(args.out_dir, exist_ok=True)

    # download, filter, save
    build_yfcc_sft_cache(args.out_dir, bl, n=args.n, hub_cache=args.hub_cache)


if __name__ == "__main__":
    main()
