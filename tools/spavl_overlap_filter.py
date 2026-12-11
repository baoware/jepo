"""Save a SPA-VL keep-mask dropping pairs above a percentile of overlap cos(Y(chosen), Y(rejected)), in training order."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F
from src.config import Config
from src.model import VL_JEPA
from src.datasets import SafeVLDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint name under checkpoints/")
    ap.add_argument("--keep_pctile", type=float, default=71.0,
                    help="keep pairs with overlap <= this percentile (drop the top tail)")
    ap.add_argument("--out", default="logs/regen/spavl_overlap_keep.npy")
    args = ap.parse_args()

    cfg = Config(); cfg.max_seq_len = 512; cfg.query_max_seq_len = 512
    dev = cfg.device
    # must match training SPA-VL construction; cap=None so the mask covers the full pre-cap order
    ds = SafeVLDataset(cfg, split="train", firewall=True, cap=None, seed=0, max_chosen_ratio=None)
    chosen = ds.dataset["chosen"]; rejected = ds.dataset["rejected"]
    n = len(chosen); print(f">>> SPA-VL firewall'd pairs: {n}", flush=True)

    m = VL_JEPA(cfg).to(dev); m.eval()
    m.load_state_dict(torch.load(os.path.join(cfg.output_dir, args.ckpt), map_location=dev))
    for p in m.parameters(): p.requires_grad = False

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
    # pair-order fingerprint lets training verify mask alignment beyond a length match
    import zlib
    blob = "\x00".join(f"{c}\x01{r}" for c, r in zip(chosen, rejected)).encode("utf-8")
    fp = os.path.splitext(args.out)[0] + "_fp.npy"
    np.save(fp, np.array([zlib.crc32(blob), len(keep)], dtype=np.int64))
    print(f">>> wrote {args.out}  (len={len(keep)})  + fingerprint {fp}", flush=True)


if __name__ == "__main__":
    main()
