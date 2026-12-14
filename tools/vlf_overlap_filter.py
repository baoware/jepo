"""Find VLFeedback pairs whose two responses are too similar, saves a mask for training."""
import argparse, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F
from src.config import Config
from src.model import VL_JEPA
from src.datasets import VLFeedbackPrefDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint name under checkpoints/")
    ap.add_argument("--keep_pctile", type=float, default=71.0,
                    help="keep pairs with overlap <= this percentile (drop the top tail)")
    ap.add_argument("--out", default="logs/vlf_overlap_keep.npy")
    args = ap.parse_args()

    cfg = Config(); cfg.max_seq_len = 512; cfg.query_max_seq_len = 512
    dev = cfg.device
    # same pairs in the same order as training
    ds = VLFeedbackPrefDataset(
        cfg, split="train",
        aspect_pairs=(("Visual Faithfulness", "Helpfulness"),),
        firewall=True,
        id_prefix_drop=("svit-", "llava-", "LLaVAMed", "PMC-VQA", "comvint", "PCAEVAL"),
        cap=None, seed=0, held_split="train")
    items = ds._items
    # text of both responses
    comps = ds._ds["completions"]
    chosen, rejected = [], []
    for it in items:
        resp = (comps[it["row_idx"]] or {}).get("response") or []
        chosen.append(resp[it["chosen_idx"]] if it["chosen_idx"] < len(resp) else "")
        rejected.append(resp[it["rejected_idx"]] if it["rejected_idx"] < len(resp) else "")
    n = len(items); print(f">>> VLFeedback pairs after dropping eval images: {n}", flush=True)

    # load model
    m = VL_JEPA(cfg).to(dev); m.eval()
    m.load_state_dict(torch.load(os.path.join(cfg.output_dir, args.ckpt), map_location=dev))
    for p in m.parameters(): p.requires_grad = False

    # embed a list of responses
    def embed(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                batch = [ds.format_pref_candidate(t or "") for t in texts[i:i + 64]]
                toks = [ds.prepare_text(b, ds.y_encoder_tokenizer, cfg.max_seq_len) for b in batch]
                ids = torch.stack([t.input_ids.squeeze(0) for t in toks]).to(dev)
                msk = torch.stack([t.attention_mask.squeeze(0) for t in toks]).to(dev)
                out.append(F.normalize(m.forward_y_encoder(ids, msk).float(), dim=-1).cpu())
                if i % 6400 == 0: print(f"  embed {i}/{len(texts)}", flush=True)
        return torch.cat(out)

    # overlap = cos(y_w, y_l), keep the pairs below the 71st percentile
    Yc = embed(chosen); Yr = embed(rejected)
    overlap = (Yc * Yr).sum(-1).numpy()
    thr = float(np.percentile(overlap, args.keep_pctile))
    keep = overlap <= thr
    print(f"\noverlap mean={overlap.mean():.3f} median={np.median(overlap):.3f} "
          f"p{args.keep_pctile:.0f}={thr:.3f}")
    print(f"keep {int(keep.sum())}/{n} ({100*keep.mean():.1f}%); dropping top "
          f"{100-args.keep_pctile:.0f}% high-overlap tail")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.save(args.out, keep)
    # checksum, training uses it to check the mask fits the data
    blob = "\x00".join(f"{it['row_idx']}\x01{it['chosen_idx']}\x01{it['rejected_idx']}"
                       for it in items).encode("utf-8")
    fp = os.path.splitext(args.out)[0] + "_fp.npy"
    np.save(fp, np.array([zlib.crc32(blob), len(keep)], dtype=np.int64))
    print(f">>> wrote {args.out}  (len={len(keep)})  + fingerprint {fp}", flush=True)


if __name__ == "__main__":
    main()
