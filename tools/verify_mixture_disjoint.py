"""Verify every SFT-mixture held image is dHash-disjoint from all components' training (diag) images."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _iter_jsonl(path):
    if not os.path.exists(path):
        return
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                yield json.loads(ln)
            except (TypeError, ValueError):
                continue


def _dhash_file(path, dhash, Image):
    try:
        return dhash(Image.open(path).convert("RGB"))
    except Exception:
        return None


def _cauldron_hashes(cdir, bucket, role, dhash, Image, cap=None):
    """dHashes of one Cauldron bucket's diag|held on-disk images."""
    from src.datasets import _JsonlImageSFTDataset as J
    p = os.path.join(cdir, f"{bucket}.{role}.jsonl")
    out, n = [], 0
    for r in _iter_jsonl(p):
        ip = J._resolve_path(cdir, r.get("image", ""))
        h = _dhash_file(ip, dhash, Image)
        if h is not None:
            out.append(h)
        n += 1
        if cap and n >= cap:
            break
    return out


def _openimages_hashes(oi_root, role, dhash, Image, cap=None):
    from src.datasets import _JsonlImageSFTDataset as J, _content_held
    cj = os.path.join(oi_root, "_sft_openimages.jsonl")
    want_held = (role == "held")
    out, n = [], 0
    for r in _iter_jsonl(cj):
        key = str(r.get("image", ""))
        if _content_held(key) != want_held:
            continue
        h = _dhash_file(J._resolve_path(oi_root, key), dhash, Image)
        if h is not None:
            out.append(h)
        n += 1
        if cap and n >= cap:
            break
    return out


def _llava_partition(cfg, bl):
    from src.datasets import VQADataset, _vqa_image_partition
    vqa = VQADataset(cfg, split="train")
    clean_diag, held = _vqa_image_partition(vqa, cfg, bl)
    return vqa, clean_diag, held


def _llava_hashes(vqa, idxs, dhash, cap=None):
    out = 0
    res = []
    for j, i in enumerate(idxs):
        if cap and j >= cap:
            break
        try:
            res.append(dhash(vqa.dataset[i]["images"][0].convert("RGB")))
        except Exception:
            pass
        out += 1
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cauldron_dir", default="data/cauldron_sft")
    ap.add_argument("--openimages_root", default="data/plm_images")
    ap.add_argument("--blocklist", default="assets/eval_phash_blocklist.txt")
    ap.add_argument("--threshold", type=int, default=5,
                    help="dHash Hamming radius (matches the eval firewall).")
    ap.add_argument("--max_llava", type=int, default=40000,
                    help="sample cap for the LLaVA decode (diag ingest + "
                         "held check); 0 => skip LLaVA entirely.")
    ap.add_argument("--out", default="logs/mixture_disjoint.json")
    args = ap.parse_args()

    from PIL import Image
    from src.phash import dhash, Blocklist
    from src.config import Config

    cfg = Config()
    bl_eval = None
    if os.path.exists(args.blocklist):
        bl_eval = Blocklist.load(args.blocklist, threshold=args.threshold)
        print(f"eval firewall blocklist: {len(bl_eval)} hashes "
              f"(for the LLaVA partition predicate)")

    trained = Blocklist(threshold=args.threshold)
    counts = {}

    for bucket in ("spine", "descr"):
        hs = _cauldron_hashes(args.cauldron_dir, bucket, "diag", dhash, Image)
        for h in hs:
            trained.add(h)
        counts[f"cauldron_{bucket}_diag"] = len(hs)
        print(f"  +{len(hs)} cauldron {bucket} diag hashes")

    oi_diag = _openimages_hashes(args.openimages_root, "diag", dhash, Image)
    for h in oi_diag:
        trained.add(h)
    counts["openimages_diag"] = len(oi_diag)
    print(f"  +{len(oi_diag)} openimages diag hashes")

    vqa = llava_diag_idx = llava_held_idx = None
    if args.max_llava > 0:
        vqa, llava_diag_idx, llava_held_idx = _llava_partition(cfg, bl_eval)
        ld = _llava_hashes(vqa, llava_diag_idx, dhash, cap=args.max_llava)
        for h in ld:
            trained.add(h)
        counts["llava_diag_sampled"] = len(ld)
        print(f"  +{len(ld)} llava diag hashes (sampled "
              f"{len(ld)}/{len(llava_diag_idx)})")

    print(f"global trained-on blocklist: {len(trained)} unique dHashes")

    report = {"threshold": args.threshold, "diag_counts": counts,
              "trained_unique": len(trained), "held": {}}
    total_coll = 0

    def _check(name, hashes):
        nonlocal total_coll
        coll = sum(1 for h in hashes if trained.collides(h))
        report["held"][name] = {"checked": len(hashes), "collisions": coll}
        total_coll += coll
        flag = "OK" if coll == 0 else "LEAK"
        print(f"  [{flag}] {name}: {coll}/{len(hashes)} held images "
              f"perceptually present in the trained-on set")

    for bucket in ("spine", "descr"):
        _check(f"cauldron_{bucket}_held",
                _cauldron_hashes(args.cauldron_dir, bucket, "held",
                                 dhash, Image))
    _check("openimages_held",
            _openimages_hashes(args.openimages_root, "held", dhash, Image))
    if args.max_llava > 0:
        _check("llava_held_sampled",
                _llava_hashes(vqa, llava_held_idx, dhash, cap=args.max_llava))

    report["total_collisions"] = total_coll
    report["verdict"] = ("CLEAN" if total_coll == 0
                         else "CROSS_COMPONENT_LEAK")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\n==== MIXTURE DISJOINTNESS: {report['verdict']} "
          f"(total cross-component held->trained collisions={total_coll}) ====")
    print(f"wrote {args.out}")
    print("NOTE: per-component held/diag disjointness is by construction; "
          "this verifies the CROSS-component guarantee. LLaVA rows are a "
          "labelled sample (--max_llava); Cauldron + OpenImages are full.")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)   # HF streaming threads can segfault at teardown; flushed
