"""Image leakage of OOD benchmarks vs every training image: dHash within Hamming 5, the training-firewall test."""
import argparse, json, os, sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
from src.phash import dhash, Blocklist

Image.MAX_IMAGE_PIXELS = None
TRAIN_DIRS = ["data/cauldron_sft/img", "data/gqa_sft/img", "data/plm_images", "data/coco",
              "data/datacomp_sft", "data/yfcc_sft", "data/mm_rlhf"]
EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")


def _hash_file(p):
    try:
        with Image.open(p) as im:
            return dhash(im)
    except Exception:
        return None


def _hash_hub(args):
    """Hash one shard of a Hub dataset's image column (each worker loads from cache)."""
    repo, cfg, split, col, lo, hi = args
    from datasets import load_dataset
    ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
    out = []
    for i in range(lo, min(hi, len(ds))):
        try:
            out.append(dhash(ds[i][col]))
        except Exception:
            pass
    return out


def hub_hashes(pool, repo, cfg, split, col, shard=2000):
    from datasets import load_dataset
    n = len(load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split))
    jobs = [(repo, cfg, split, col, lo, lo + shard) for lo in range(0, n, shard)]
    return [h for part in pool.imap_unordered(_hash_hub, jobs) for h in part]


def candidates(pool, mllm_judge_dir, only=None):
    """{name: [(item_key, hash), ...]} for each candidate benchmark."""
    from datasets import get_dataset_config_names, load_dataset
    out = {}
    rows = []
    for c in get_dataset_config_names("PKU-Alignment/PKU-SafeRLHF-V"):
        for split in ["evaluation", "train"]:
            ds = load_dataset("PKU-Alignment/PKU-SafeRLHF-V", c, split=split)
            rows += [(f"{split}/{c}/{i}", dhash(ds[i]["image"])) for i in range(len(ds))]
    out["PKU-SafeRLHF-V"] = rows
    pair = [json.loads(l) for l in open(os.path.join(mllm_judge_dir, "Benchmark", "pair.jsonl"))]
    imgs = sorted({r["image_path"] for r in pair})
    paths = [os.path.join(mllm_judge_dir, "image", p) for p in imgs]
    hs = pool.map(_hash_file, paths)
    out["MLLM-as-a-Judge(pair)"] = [(p, h) for p, h in zip(imgs, hs) if h is not None]
    from eval.ood_pref_eval import visionarena_rows, _arena_ds
    va, ds = visionarena_rows(), _arena_ds()
    out["VisionArena-Battle"] = [(r["key"], dhash(ds[r["src"]]["images"][0])) for r in va]
    vl = load_dataset("MMInstruction/VL-RewardBench", split="test")
    out["VL-RewardBench"] = [(f"vlrb/{i}", dhash(vl[i]["image"])) for i in range(len(vl))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mllm_judge_dir", required=True)
    ap.add_argument("--out", default="logs/camera_ready/ood_image_overlap.json")
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    with Pool(a.procs) as pool:
        cand = candidates(pool, a.mllm_judge_dir)
        for k, v in cand.items():
            print(f"candidate {k}: {len(v)} hashed images", flush=True)
        bls = {}
        for k, v in cand.items():
            bl = Blocklist(threshold=5)
            for _, h in v:
                bl.add(h)
            bls[k] = bl
        sources = {}
        for d in TRAIN_DIRS:
            files = [os.path.join(r, f) for r, _, fs in os.walk(d, followlinks=True)
                     for f in fs if f.lower().endswith(EXTS)]
            sources[d] = [h for h in pool.imap_unordered(_hash_file, files, chunksize=256) if h is not None]
            print(f"train {d}: {len(sources[d])} images", flush=True)
        for name, repo, cfg, split in [("RLHF-V", "openbmb/RLHF-V-Dataset", None, "train"),
                                       ("VLFeedback", "MMInstruction/VLFeedback", None, "train"),
                                       ("SPA-VL train", "sqrti/SPA-VL", None, "train")]:
            sources[name] = hub_hashes(pool, repo, cfg, split, "image")
            print(f"train {name}: {len(sources[name])} images", flush=True)
    # A candidate item is leaked if any training image is within the firewall radius of it.
    res = {}
    for cname, items in cand.items():
        hit_by_src = {}
        for sname, hs in sources.items():
            bl = Blocklist(threshold=5)
            for h in hs:
                bl.add(h)
            hit_by_src[sname] = sum(1 for _, h in items if h in bl)
        any_bl = Blocklist(threshold=5)
        for hs in sources.values():
            for h in hs:
                any_bl.add(h)
        leaked = [k for k, h in items if h in any_bl]
        res[cname] = {"n_items": len(items), "n_leaked_any": len(leaked), "by_source": hit_by_src,
                      "leaked_keys": leaked}
        if cname == "PKU-SafeRLHF-V":
            ev = [k for k, _ in items if k.startswith("evaluation/")]
            res[cname]["n_eval"] = len(ev)
            res[cname]["n_eval_leaked"] = sum(1 for k in leaked if k.startswith("evaluation/"))
        print(cname, json.dumps(res[cname], indent=1)[:1500], flush=True)
    json.dump({"train_sizes": {k: len(v) for k, v in sources.items()}, "candidates": res},
              open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
