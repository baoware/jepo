"""Download the OpenImages photos used by PLM-Image-Auto."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import REVISIONS                                   # noqa: E402

OPENIMAGES_BUCKET = "https://open-images-dataset.s3.amazonaws.com"


# where to save an image
def _local_path(image_root: str, plm_image: str) -> str:
    # PLM paths start with a slash
    rel = plm_image.lstrip("/")
    return os.path.join(image_root, rel)


# save the list of picked images
def _write_manifest(image_root: str, keys) -> None:
    os.makedirs(image_root, exist_ok=True)
    mf = os.path.join(image_root, "_manifest_openimages.txt")
    with open(mf, "w") as f:
        for k in keys:
            f.write(k + "\n")
    print(f"wrote manifest: {mf} ({len(keys)} keys)")


# download url for an image
def _oi_url(plm_image: str) -> str:
    base = os.path.basename(plm_image)
    img_id = os.path.splitext(base)[0]
    return f"{OPENIMAGES_BUCKET}/train/{img_id}.jpg"


# random subset that is the same on every run
def _keep(plm_img: str, sample_bp: int) -> bool:
    if sample_bp >= 10000:
        return True
    h = int(hashlib.sha256(plm_img.encode()).hexdigest()[:8], 16) % 10000
    return h < sample_bp


# download one image
def _fetch_one(plm_img: str, image_root: str):
    url = _oi_url(plm_img)
    dst = _local_path(image_root, plm_img)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return ("skip", plm_img, url, 0)  # already downloaded
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "plm-subset-fetch"})
        with urllib.request.urlopen(req, timeout=25) as r:
            data = r.read()
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        tmp = dst + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dst)
        return ("ok", plm_img, url, len(data))
    except Exception as e:
        return ("miss", plm_img, url, f"{type(e).__name__}: {e}")


# pick images, then download them in parallel
def fetch_openimages(n: int, image_root: str, sample_bp: int, workers: int) -> None:
    from datasets import load_dataset
    from concurrent.futures import ThreadPoolExecutor, as_completed
    ds = load_dataset("facebook/PLM-Image-Auto", "openimages",
                      split="train", streaming=True, revision=REVISIONS["facebook/PLM-Image-Auto"])
    targets, scanned, picked = [], 0, 0
    for row in ds:
        scanned += 1
        p = row.get("image")
        if _keep(p, sample_bp):
            targets.append(p)
            picked += 1
            if picked >= n:
                break
        elif scanned <= 20:  # left over from our first test download
            targets.append(p)
    print(f"selected {len(targets)} target images "
          f"(scanned {scanned} rows, sample_bp={sample_bp})")
    _write_manifest(image_root, targets)
    ok = miss = skip = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fetch_one, p, image_root) for p in targets]
        for i, fut in enumerate(as_completed(futs), 1):
            status, plm_img, url, info = fut.result()
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                miss += 1
                print(f"  MISS {plm_img} <- {url} ({info})")
            if i % 500 == 0:
                print(f"  [{i}/{len(targets)}] ok={ok} skip={skip} "
                      f"miss={miss} ({time.time()-t0:.0f}s)")
    done = ok + skip
    total = done + miss
    rate = done / total if total else 0.0
    print(f"\nopenimages: resolved {done}/{total} = {rate:.1%} "
          f"(ok={ok} skip(existing)={skip} miss={miss}) "
          f"under {image_root} "
          f"in {time.time()-t0:.0f}s")
    if rate < 0.95:
        print("WARNING: more than 5% of the images are missing")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=150000, help="images to sample")
    ap.add_argument("--image_root", type=str, default="data/plm_images")
    ap.add_argument("--sample_bp", type=int, default=2000,
                    help="Share of rows to sample, in basis points (2000 = 20%%).")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--build_sft_cache", action="store_true",
                    help="cache the questions and answers for the downloaded images")
    args = ap.parse_args()
    # build the cache, or download
    if args.build_sft_cache:
        from src.datasets import build_openimages_sft_cache
        build_openimages_sft_cache(args.image_root)
    else:
        fetch_openimages(args.n, args.image_root, args.sample_bp, args.workers)


if __name__ == "__main__":
    main()
    # streaming datasets can crash on exit, so quit directly
    sys.stdout.flush()
    os._exit(0)
