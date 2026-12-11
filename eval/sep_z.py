"""Floor-relative preference margin: z = (cos - floor_mean_i) / floor_sd_i, separation = z_chosen - z_rejected.
The floor is cos(pred_i, every other pool answer); raw margins are not comparable across checkpoints
because preference training shifts the global cosine scale."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F
from src.config import Config
from src.run_meta import provenance as _prov, banner as _prov_banner
from src.model import VL_JEPA
from src.datasets import SPAVLDataset, RLHFDataset, VLFeedbackPrefDataset


def make_ds(name, cfg):
    """Return (dataset, default_lo) for one preference axis."""
    if name == "spavl":       # safety axis (held tail idx>=6700)
        return SPAVLDataset(cfg), 6700
    if name == "rlhfv":       # hallucination axis
        return RLHFDataset(cfg, split="train", firewall=True, held_split="held"), 0
    if name == "vlfeedback":  # helpfulness / visual-faithfulness axis
        return VLFeedbackPrefDataset(cfg, split="train", firewall=True, held_split="held"), 0
    raise ValueError(name)


def winlose(name, b):
    return b["win_ids"], b["win_mask"], b["lose_ids"], b["lose_mask"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True,
                    help="checkpoint names under checkpoints/ (or paths relative to it)")
    ap.add_argument("--dataset", default="spavl",
                    choices=["spavl", "rlhfv", "vlfeedback"])
    ap.add_argument("--lo", type=int, default=-1, help="-1 = dataset default")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out_jsonl", default="logs/regen/sep_z.jsonl")
    ap.add_argument("--per_example_jsonl", default=None,
                    help="also dump per-example sep_Z / correctness for paired tests")
    ap.add_argument("--batch_size", type=int, default=None,
                    help="Override cfg.batch_size; pin it to make sep_Z reproducible.")
    args = ap.parse_args()

    cfg = Config()
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    print(_prov_banner(_prov(batch_size=cfg.batch_size)), flush=True)
    cfg.max_seq_len = 512; cfg.query_max_seq_len = 512
    dev = cfg.device
    ds, def_lo = make_ds(args.dataset, cfg)
    lo = def_lo if args.lo < 0 else args.lo
    idxs = list(range(lo, min(lo + args.n, len(ds))))
    n = len(idxs)
    print(f">>> {args.dataset}: {n} examples (idx {idxs[0]}-{idxs[-1]})", flush=True)

    rows_out, summary, per_example = [], [], []
    for ckpt in args.ckpts:
        m = VL_JEPA(cfg).to(dev); m.eval()
        m.load_state_dict(torch.load(os.path.join(cfg.output_dir, ckpt), map_location=dev))
        for p in m.parameters():
            p.requires_grad = False

        preds, yc, yr = [], [], []
        with torch.no_grad():
            for j0 in range(0, n, 16):
                chunk = idxs[j0:j0 + 16]
                items = [ds[j] for j in chunk]
                v = torch.stack([it["video"] for it in items]).to(dev)
                qi = torch.stack([it["q_ids"] for it in items]).to(dev)
                preds.append(m.forward_predictor(v, qi).float())
                wl = [winlose(args.dataset, it) for it in items]
                for slot, acc in [(0, yc), (2, yr)]:   # 0=win_ids, 2=lose_ids
                    ids = torch.stack([w[slot] for w in wl]).to(dev)
                    msk = torch.stack([w[slot + 1] for w in wl]).to(dev)
                    acc.append(F.normalize(m.forward_y_encoder(ids, msk).float(), dim=-1))
        P = torch.cat(preds)            # [n,d]
        YC = torch.cat(yc); YR = torch.cat(yr)
        E = torch.empty(2 * n, P.shape[1], device=dev)   # interleaved pool: [c0,r0,c1,r1,...]
        E[0::2] = YC; E[1::2] = YR
        del m; torch.cuda.empty_cache()

        cos_c = (P * YC).sum(-1)        # [n]
        cos_r = (P * YR).sum(-1)
        COS = P @ E.T                   # [n, 2n] cos(pred_i, every answer)
        # floor = mean/sd over all answers EXCEPT this example's own chosen/rejected
        z_c = torch.empty(n); z_r = torch.empty(n); fmean = torch.empty(n); fsd = torch.empty(n)
        for i in range(n):
            mask = torch.ones(2 * n, dtype=torch.bool, device=dev)
            mask[2 * i] = False; mask[2 * i + 1] = False
            fl = COS[i, mask]
            mu, sd = fl.mean(), fl.std().clamp(min=1e-6)
            fmean[i] = mu; fsd[i] = sd
            z_c[i] = (cos_c[i] - mu) / sd
            z_r[i] = (cos_r[i] - mu) / sd
        sep = z_c - z_r
        acc = (cos_c > cos_r).float().mean().item() * 100
        rej_below = (cos_r < fmean.to(dev)).float().mean().item() * 100
        cho_above = (cos_c > fmean.to(dev)).float().mean().item() * 100

        # key rows by bare checkpoint name regardless of subdir
        ckpt_name = os.path.basename(ckpt)
        rec = dict(**_prov(batch_size=cfg.batch_size, ckpt=ckpt),
                   ckpt=ckpt_name, dataset=args.dataset, n=n,
                   floor_mean=fmean.mean().item(), floor_sd=fsd.mean().item(),
                   cos_chosen=cos_c.mean().item(), cos_rejected=cos_r.mean().item(),
                   raw_margin=(cos_c - cos_r).mean().item(),
                   z_chosen=z_c.mean().item(), z_rejected=z_r.mean().item(),
                   separation_z=sep.mean().item(),
                   acc=acc, rej_below_floor=rej_below, chosen_above_floor=cho_above)
        summary.append(rec); rows_out.append(rec)
        if args.per_example_jsonl:
            # idxs are deterministic, so rows pair example-wise across ckpts (Wilcoxon / McNemar)
            per_example.append(dict(ckpt=ckpt_name, dataset=args.dataset, idxs=idxs,
                                    sep=sep.tolist(),
                                    correct=(cos_c > cos_r).int().tolist()))
        print(f"\n== {ckpt} ==", flush=True)
        print(f"  floor: mean={rec['floor_mean']:+.3f} sd={rec['floor_sd']:.3f}  (collapse meter; lower mean = more spread)")
        print(f"  cos  : chosen={rec['cos_chosen']:+.3f} rejected={rec['cos_rejected']:+.3f} raw_margin={rec['raw_margin']:+.3f}")
        print(f"  z    : chosen={rec['z_chosen']:+.2f} rejected={rec['z_rejected']:+.2f} separation={rec['separation_z']:+.2f} (floor-sd units)")
        print(f"  acc={rec['acc']:.1f}%  chosen>floor={rec['chosen_above_floor']:.1f}%  rejected<floor={rec['rej_below_floor']:.1f}%")

    print(f"\n{'ckpt':34s} {'floor':>6s} {'rawM':>6s} {'sepZ':>6s} {'acc':>6s} {'rej<fl':>7s}")
    for r in summary:
        print(f"{r['ckpt']:34s} {r['floor_mean']:+6.3f} {r['raw_margin']:+6.3f} "
              f"{r['separation_z']:+6.2f} {r['acc']:5.1f}% {r['rej_below_floor']:6.1f}%")
    os.makedirs(os.path.dirname(args.out_jsonl) or ".", exist_ok=True)
    with open(args.out_jsonl, "w") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    print(f">>> wrote {args.out_jsonl}", flush=True)
    if args.per_example_jsonl:
        os.makedirs(os.path.dirname(args.per_example_jsonl) or ".", exist_ok=True)
        with open(args.per_example_jsonl, "w") as f:
            for r in per_example:
                f.write(json.dumps(r) + "\n")
        print(f">>> wrote {args.per_example_jsonl}", flush=True)


if __name__ == "__main__":
    main()
