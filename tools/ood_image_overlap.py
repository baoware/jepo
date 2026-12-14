"""List out-of-distribution test items whose image is also in our training data, eval.ood_pref_eval skips them."""
import argparse, json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
from datasets import load_dataset
from eval.ood_pref_eval import ROWS, PairSet
from src.config import Config, REVISIONS
from src.phash import dhash

TRAIN_FOLDERS = ["data/cauldron_sft/img", "data/gqa_sft_fullans/img", "data/plm_images", "data/coco",
                 "data/datacomp_sft", "data/yfcc_sft", "data/mm_rlhf"]
TRAIN_REPOS = ["openbmb/RLHF-V-Dataset", "MMInstruction/VLFeedback", "sqrti/SPA-VL"]


def hash_file(path):
    with Image.open(path) as image:
        return dhash(image)


def hash_rows(args):
    repo, start, stop = args
    data = load_dataset(repo, split="train", revision=REVISIONS[repo])
    return [dhash(data[i]["image"]) for i in range(start, min(stop, len(data)))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", nargs="+", default=["mllmjudge", "saferlhfv", "visionarena"])
    ap.add_argument("--out", default="data/ood_items_to_skip.json")
    ap.add_argument("--procs", type=int, default=16)
    args = ap.parse_args()

    files = [os.path.join(root, name) for folder in TRAIN_FOLDERS
             for root, _, names in os.walk(folder, followlinks=True)
             for name in names if name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    with Pool(args.procs) as pool:
        train = set(pool.imap_unordered(hash_file, files, chunksize=256))
        for repo in TRAIN_REPOS:
            n = len(load_dataset(repo, split="train", revision=REVISIONS[repo]))
            for hashes in pool.imap_unordered(hash_rows, [(repo, i, i + 2000) for i in range(0, n, 2000)]):
                train.update(hashes)
    print(f"{len(train)} different training images")

    skip = {}
    for bench in args.bench:
        items = PairSet(Config(), ROWS[bench](), bench)
        skip[bench] = [r["key"] for r in items.rows if dhash(items._image(r)) in train]
        print(f"{bench}: {len(skip[bench])} of {len(items)} items share an image with the training data")
    with open(args.out, "w") as f:
        json.dump(skip, f, indent=1)


if __name__ == "__main__":
    main()
