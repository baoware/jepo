"""Build the eval-pHash-filtered YFCC15M anti-forget SFT cache (yfcc_antiforget.jsonl)."""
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
                    help="number of firewalled survivors to materialize.")
    ap.add_argument("--hub_cache", default=None,
                    help="dir holding datasets--Kaichengalex--YFCC15M "
                    "(default YFCC15M_CACHE / HF_HUB_CACHE).")
    args = ap.parse_args()

    if not os.path.exists(args.blocklist):
        raise SystemExit(
            f"eval pHash blocklist missing ({args.blocklist}); run "
            f"`python -u -m tools.build_eval_phash_blocklist` first.")
    bl = Blocklist.load(args.blocklist, threshold=args.threshold)
    print(f"firewall: {len(bl)} eval pHashes (threshold={args.threshold}, "
          f"signature={bl.signature()})")
    os.makedirs(args.out_dir, exist_ok=True)

    build_yfcc_sft_cache(args.out_dir, bl, n=args.n, hub_cache=args.hub_cache)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
