"""Fetch a stable-hash subset of PLM-Image-Auto OpenImages images per item from the public CVDF bucket."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OPENIMAGES_BUCKET = "https://open-images-dataset.s3.amazonaws.com"


def _local_path(image_root: str, plm_image: str) -> str:
    # PLM paths start with '/', which would make os.path.join discard image_root
    rel = plm_image.lstrip("/")
    return os.path.join(image_root, rel)


def _manifest_file(image_root: str, subset: str) -> str:
    return os.path.join(image_root, f"_manifest_{subset}.txt")


def _write_manifest(image_root: str, subset: str, keys) -> None:
    """Persist the selected PLM `image` keys; build_openimages_sft_cache keeps only these."""
    os.makedirs(image_root, exist_ok=True)
    mf = _manifest_file(image_root, subset)
    with open(mf, "w") as f:
        for k in keys:
            f.write(k + "\n")
    print(f"wrote manifest: {mf} ({len(keys)} keys)")


def rebuild_manifest(image_root: str, subset: str) -> None:
    """Rebuild the manifest from images on disk (key = '/' + relpath, PLM's form)."""
    keys = []
    for dirpath, _, files in os.walk(image_root):
        for fn in files:
            if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            rel = os.path.relpath(os.path.join(dirpath, fn), image_root)
            keys.append("/" + rel)
    _write_manifest(image_root, subset, keys)


def _oi_url(plm_image: str) -> str:
    # '/train_8/82a6703877ab151b.jpg' -> split 'train', id '82a6...'
    base = os.path.basename(plm_image)
    img_id = os.path.splitext(base)[0]
    return f"{OPENIMAGES_BUCKET}/train/{img_id}.jpg"


def _keep(plm_img: str, sample_bp: int) -> bool:
    """Stable uniform sample: keep iff sha256(path) % 10000 < sample_bp (first-N would be one shard)."""
    if sample_bp >= 10000:
        return True
    h = int(hashlib.sha256(plm_img.encode()).hexdigest()[:8], 16) % 10000
    return h < sample_bp


def _fetch_one(plm_img: str, image_root: str, probe: bool):
    url = _oi_url(plm_img)
    dst = _local_path(image_root, plm_img)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return ("skip", plm_img, url, 0)          # resume-safe
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "plm-subset-fetch"})
        with urllib.request.urlopen(req, timeout=25) as r:
            data = r.read()
        if not probe:
            os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
            tmp = dst + ".part"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dst)                  # atomic; resume-safe
        return ("ok", plm_img, url, len(data))
    except Exception as e:
        return ("miss", plm_img, url, f"{type(e).__name__}: {e}")


def fetch_openimages(n: int, image_root: str, probe: bool,
                     sample_bp: int, workers: int) -> None:
    from datasets import load_dataset
    from concurrent.futures import ThreadPoolExecutor, as_completed
    ds = load_dataset("facebook/PLM-Image-Auto", "openimages",
                       split="train", streaming=True)
    targets, scanned = [], 0
    for row in ds:
        scanned += 1
        p = row.get("image")
        if isinstance(p, str) and _keep(p, sample_bp):
            targets.append(p)
            if len(targets) >= n:
                break
    print(f"selected {len(targets)} target images "
          f"(scanned {scanned} rows, sample_bp={sample_bp})")
    if not probe:
        _write_manifest(image_root, "openimages", targets)
    ok = miss = skip = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch_one, p, image_root, probe) for p in targets]
        for i, fut in enumerate(as_completed(futs), 1):
            status, plm_img, url, info = fut.result()
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                miss += 1
                print(f"  MISS {plm_img} <- {url} ({info})")
            if probe or i % 500 == 0:
                print(f"  [{i}/{len(targets)}] ok={ok} skip={skip} "
                      f"miss={miss} ({time.time()-t0:.0f}s)")
    done = ok + skip
    total = done + miss
    rate = done / total if total else 0.0
    print(f"\nopenimages: resolved {done}/{total} = {rate:.1%} "
          f"(ok={ok} skip(existing)={skip} miss={miss}) "
          f"{'PROBE(no writes)' if probe else f'under {image_root}'} "
          f"in {time.time()-t0:.0f}s")
    if rate < 0.95:
        print("WARNING: <95% resolved — investigate before relying on this "
              "for SFT (the loader skip-counter will also surface it).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--subset", choices=["openimages"],
                    required=True)
    ap.add_argument("--n", type=int, default=15, help="max images to fetch")
    ap.add_argument("--image_root", type=str, default="data/plm_images")
    ap.add_argument("--probe", action="store_true",
                    help="Fetch + report hit-rate but DO NOT write files.")
    ap.add_argument("--sample_bp", type=int, default=10000,
                    help="Stable-hash sample in basis-points of 10000 "
                    "(10000=all; 200=2%% spread across the stream). Use <10000 "
                    "for a representative subset rather than first-N.")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--rebuild_manifest", action="store_true",
                    help="Skip fetch; (re)build _manifest_<subset>.txt from "
                    "images already on disk (no re-download).")
    ap.add_argument("--build_sft_cache", action="store_true",
                    help="Skip fetch; stream PLM openimages once and persist "
                    "_sft_openimages.jsonl ({image,q,a}) for the manifested "
                    "images on disk (read by OpenImagesHeldEvalDataset).")
    args = ap.parse_args()
    if args.build_sft_cache:
        from src.datasets import build_openimages_sft_cache
        build_openimages_sft_cache(args.image_root)
    elif args.rebuild_manifest:
        rebuild_manifest(args.image_root, args.subset)
    else:
        fetch_openimages(args.n, args.image_root, args.probe,
                         args.sample_bp, args.workers)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # HF streaming threads segfault at teardown; output is flushed
