"""SPA-VL length-confound check: accuracy stratified by len(chosen)-len(rejected), and preference-vs-length direction angle."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F
from src.config import Config
from src.model import VL_JEPA
from eval.sep_z import make_ds, winlose
from src.run_meta import provenance as _prov, banner as _prov_banner


def length_dir(ans_emb, lens):
    """1-D direction in embedding space most predictive of token count (OLS weight)."""
    X = ans_emb - ans_emb.mean(0, keepdim=True)
    y = (lens - lens.mean()).unsqueeze(1)
    w = torch.linalg.lstsq(X, y).solution.squeeze(1)   # [d]
    return F.normalize(w, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True,
                    help="checkpoint names under checkpoints/")
    ap.add_argument("--dataset", default="spavl")
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--lo", type=int, default=-1,
                    help="-1 = dataset default from make_ds; the paper uses 0, "
                         "i.e. the head slice shared with the two-way columns")
    ap.add_argument("--thr", type=int, default=10, help="token-count band for near_equal")
    ap.add_argument("--out_jsonl", default="logs/regen/spavl_length_stratified.jsonl")
    ap.add_argument("--npz_dir", default="logs/regen/strat_emb")
    ap.add_argument("--batch_size", type=int, default=None,
                    help="Override cfg.batch_size; pin it to make the strata reproducible.")
    args = ap.parse_args()

    cfg = Config(); cfg.max_seq_len = 512; cfg.query_max_seq_len = 512
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    print(_prov_banner(_prov(batch_size=cfg.batch_size)), flush=True)
    dev = cfg.device
    ds, lo0 = make_ds(args.dataset, cfg)
    if args.lo >= 0:
        lo0 = args.lo
    idxs = list(range(lo0, min(lo0 + args.n, len(ds)))); n = len(idxs)
    os.makedirs(args.npz_dir, exist_ok=True)
    print(f">>> {args.dataset}: {n} pairs", flush=True)

    out = []
    for ckpt in args.ckpts:
        m = VL_JEPA(cfg).to(dev); m.eval()
        m.load_state_dict(torch.load(os.path.join(cfg.output_dir, ckpt), map_location=dev))
        for p in m.parameters(): p.requires_grad = False
        P, YC, YR, lc, lr = [], [], [], [], []
        with torch.no_grad():
            for j0 in range(0, n, 16):
                items = [ds[j] for j in idxs[j0:j0 + 16]]
                v = torch.stack([it["video"] for it in items]).to(dev)
                qi = torch.stack([it["q_ids"] for it in items]).to(dev)
                wl = [winlose(args.dataset, it) for it in items]
                wid = torch.stack([w[0] for w in wl]).to(dev); wm = torch.stack([w[1] for w in wl]).to(dev)
                lid = torch.stack([w[2] for w in wl]).to(dev); lm = torch.stack([w[3] for w in wl]).to(dev)
                # bf16 to match eval_retrieval_rank.py (tab:main, tab:component); fp32 flips near-ties (59.0 vs 58.9)
                with torch.autocast(device_type="cuda" if "cuda" in cfg.device else "cpu",
                                    dtype=torch.bfloat16):
                    P.append(m.forward_predictor(v, qi).float())
                    YC.append(m.forward_y_encoder(wid, wm).float())
                    YR.append(m.forward_y_encoder(lid, lm).float())
                lc += wm.sum(-1).tolist(); lr += lm.sum(-1).tolist()
        del m; torch.cuda.empty_cache()
        Pn = F.normalize(torch.cat(P), dim=-1)
        Cn = F.normalize(torch.cat(YC), dim=-1); Rn = F.normalize(torch.cat(YR), dim=-1)
        lc = torch.tensor(lc).float(); lr = torch.tensor(lr).float()
        dlen = (lc - lr).to(dev)
        cos_c = (Pn * Cn).sum(-1); cos_r = (Pn * Rn).sum(-1)
        margin = (cos_c - cos_r).cpu()

        # preference direction vs length direction (on the answer-embedding pool)
        allans = torch.cat([Cn, Rn], 0); alllen = torch.cat([lc, lr]).to(dev)
        u_len = length_dir(allans, alllen)
        u_pref = F.normalize((Cn - Rn).mean(0), dim=0)
        ang = float(torch.rad2deg(torch.arccos((u_pref * u_len).sum().abs().clamp(max=1.0))))

        d = dlen.cpu()
        strata = {
            "chosen_SHORTER": d < -args.thr,
            "near_equal":     d.abs() <= args.thr,
            "chosen_longer":  d > args.thr,
            "ALL":            torch.ones_like(d, dtype=torch.bool),
        }
        print(f"\n== {ckpt} ==   pref-dir vs length-dir angle = {ang:5.1f} deg")
        rec = {"ckpt": ckpt, "n": n, "pref_len_angle_deg": ang, "strata": {},
               **_prov(batch_size=cfg.batch_size, ckpt=ckpt)}
        for nm, mask in strata.items():
            k = int(mask.sum())
            if k == 0: continue
            acc = float((margin[mask] > 0).float().mean() * 100)
            mm = float(margin[mask].mean())
            print(f"  {nm:15s} n={k:4d}  acc={acc:5.1f}%  mean_margin={mm:+.4f}")
            rec["strata"][nm] = dict(n=k, acc=acc, mean_margin=mm)
        out.append(rec)
        np.savez(os.path.join(args.npz_dir, ckpt.replace(".pt", "") + ".npz"),
                 pred=Pn.cpu().numpy(), chosen=Cn.cpu().numpy(), rejected=Rn.cpu().numpy(),
                 dlen=d.numpy(), margin=margin.numpy())

    with open(args.out_jsonl, "a") as f:
        for r in out: f.write(json.dumps(r) + "\n")
    print(f"\n>>> wrote {args.out_jsonl} + npz to {args.npz_dir}", flush=True)


if __name__ == "__main__":
    main()
