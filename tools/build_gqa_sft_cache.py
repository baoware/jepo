"""Build the eval-pHash-filtered GQA train_balanced SFT cache (gqa.diag.jsonl); held eval is testdev_balanced."""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.phash import Blocklist                                     # noqa: E402
from src.datasets import build_gqa_sft_cache                        # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out_dir", default="data/gqa_sft")
    ap.add_argument("--blocklist", default="assets/eval_phash_blocklist.txt")
    ap.add_argument("--threshold", type=int, default=5)
    ap.add_argument("--hub_cache", default=None,
                    help="HF hub dir holding datasets--lmms-lab--GQA "
                    "(default: HF_HUB_CACHE or ~/.cache/huggingface/hub)")
    ap.add_argument("--max_images", type=int, default=None,
                    help="cap kept images (smoke / downscale)")
    ap.add_argument("--max_qa_per_image", type=int, default=None,
                    help="cap QA turns per image")
    ap.add_argument("--full_answer", action="store_true",
                    help="use GQA fullAnswer (descriptive sentence) instead of "
                         "the 1-word answer -> higher-entropy, image-specific "
                         "target (anti image-blindness).")
    ap.add_argument("--split", default="train_balanced",
                    help="GQA parquet split: 'train_balanced' (SFT) or "
                         "'testdev_balanced' (held eval).")
    ap.add_argument("--out_name", default="gqa.diag.jsonl",
                    help="output jsonl name, e.g. gqa.held.jsonl for testdev.")
    args = ap.parse_args()

    if not os.path.exists(args.blocklist):
        raise SystemExit(
            f"eval pHash blocklist missing ({args.blocklist}); the GQA "
            f"firewall is mandatory (GQA images = VG/COCO -> POPE collision) — "
            f"run `python -u -m tools.build_eval_phash_blocklist` first.")
    bl = Blocklist.load(args.blocklist, threshold=args.threshold)
    print(f"firewall: {len(bl)} eval pHashes (threshold={args.threshold}, "
          f"signature={bl.signature()})")
    os.makedirs(args.out_dir, exist_ok=True)

    build_gqa_sft_cache(
        args.out_dir, bl, hub_cache=args.hub_cache,
        max_images=args.max_images, max_qa_per_image=args.max_qa_per_image,
        use_full_answer=args.full_answer, split=args.split,
        out_name=args.out_name)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
