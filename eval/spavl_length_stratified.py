"""SPA-VL accuracy split by response length, to check the gain is not just longer responses."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F
from src.config import Config
from src.model import VL_JEPA
from eval.sep_z import make_ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True,
                    help="checkpoint names under checkpoints/")
    ap.add_argument("--dataset", default="spavl")
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--lo", type=int, default=-1,
                    help="first example to use, the paper uses 0")
    ap.add_argument("--thr", type=int, default=10, help="token-count band for near_equal")
    ap.add_argument("--out_jsonl", default="logs/spavl_length_stratified.jsonl")
    ap.add_argument("--batch_size", type=int, default=None,
                    help="Override cfg.batch_size; pin it to make the strata reproducible.")
    args = ap.parse_args()

    cfg = Config(); cfg.max_seq_len = 512; cfg.query_max_seq_len = 512
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    dev = cfg.device
    ds, lo0 = make_ds(args.dataset, cfg)
    if args.lo >= 0:
        lo0 = args.lo
    idxs = list(range(lo0, min(lo0 + args.n, len(ds)))); n = len(idxs)
    os.makedirs(os.path.dirname(args.out_jsonl) or ".", exist_ok=True)
    print(f">>> {args.dataset}: {n} pairs", flush=True)

    out = []
    for ckpt in args.ckpts:
        # load model
        m = VL_JEPA(cfg).to(dev); m.eval()
        m.load_state_dict(torch.load(os.path.join(cfg.output_dir, ckpt), map_location=dev))
        for p in m.parameters(): p.requires_grad = False
        P, YC, YR, lc, lr = [], [], [], [], []
        with torch.no_grad():
            for j0 in range(0, n, 16):
                items = [ds[j] for j in idxs[j0:j0 + 16]]
                v = torch.stack([it["video"] for it in items]).to(dev)
                qi = torch.stack([it["q_ids"] for it in items]).to(dev)
                wid = torch.stack([it["win_ids"] for it in items]).to(dev)
                wm = torch.stack([it["win_mask"] for it in items]).to(dev)
                lid = torch.stack([it["lose_ids"] for it in items]).to(dev)
                lm = torch.stack([it["lose_mask"] for it in items]).to(dev)
                # bf16, same as eval_retrieval_rank.py
                with torch.autocast(device_type="cuda" if "cuda" in cfg.device else "cpu",
                                    dtype=torch.bfloat16):
                    P.append(m.forward_predictor(v, qi).float())
                    YC.append(m.forward_y_encoder(wid, wm).float())
                    YR.append(m.forward_y_encoder(lid, lm).float())
                lc += wm.sum(-1).tolist(); lr += lm.sum(-1).tolist()
        del m; torch.cuda.empty_cache()
        # chosen minus rejected similarity
        Pn = F.normalize(torch.cat(P), dim=-1)
        Cn = F.normalize(torch.cat(YC), dim=-1); Rn = F.normalize(torch.cat(YR), dim=-1)
        lc = torch.tensor(lc).float(); lr = torch.tensor(lr).float()
        d = lc - lr  # length difference in tokens
        cos_c = (Pn * Cn).sum(-1); cos_r = (Pn * Rn).sum(-1)
        margin = (cos_c - cos_r).cpu()

        # accuracy per length group
        strata = {
            "chosen_SHORTER": d < -args.thr,
            "near_equal":     d.abs() <= args.thr,
            "chosen_longer":  d > args.thr,
            "ALL":            torch.ones_like(d, dtype=torch.bool),
        }
        print(f"\n== {ckpt} ==")
        rec = {"ckpt": ckpt, "n": n, "batch_size": cfg.batch_size,
               "strata": {}}
        for nm, mask in strata.items():
            k = int(mask.sum())
            if k == 0: continue
            acc = float((margin[mask] > 0).float().mean() * 100)
            mm = float(margin[mask].mean())
            print(f"  {nm:15s} n={k:4d}  acc={acc:5.1f}%  mean_margin={mm:+.4f}")
            rec["strata"][nm] = dict(n=k, acc=acc, mean_margin=mm)
        out.append(rec)

    with open(args.out_jsonl, "a") as f:
        for r in out: f.write(json.dumps(r) + "\n")
    print(f"\n>>> wrote {args.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
