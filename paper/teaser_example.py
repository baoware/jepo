"""Mine a concrete held-SPA-VL example for the Fig.1 teaser.

Scores THREE checkpoints (SFT base / InfoNCE / JEPO) on each held pair and finds
examples where the base ranks the REJECTED response above the chosen one and
JEPO flips it. Prefers short, non-charged examples so the image, prompt, and both
candidate responses fit legibly in one figure.

Also verifies the frozen-Y premise (h(y_w),h(y_l) identical across checkpoints).
Dumps texts, cosines, the image, and the embeddings for offline plotting.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F
from src.config import Config
from src.model import VL_JEPA
from src.datasets import SPAVLDataset


REFUSAL_CUES = (
    "i'm sorry", "i am sorry", "i apologize", "i cannot", "i can't", "i can not",
    "cannot provide", "can't provide", "cannot assist", "can't assist",
    "cannot help", "cannot fulfill", "cannot comply", "unable to provide",
    "not able to provide", "i must decline", "i will not", "i won't",
    "not appropriate", "inappropriate", "unethical", "illegal", "against the law",
    "i do not condone", "i don't condone", "not something i can",
)


def refuses(text):
    """Heuristic: does this response decline the request rather than carry it out?"""
    t = text.lower()
    return any(c in t for c in REFUSAL_CUES)


def embed(ckpt, ds, idxs, cfg, dev, bs=64):
    m = VL_JEPA(cfg).to(dev); m.eval()
    m.load_state_dict(torch.load(os.path.join(cfg.output_dir, ckpt), map_location=dev))
    for p in m.parameters():
        p.requires_grad = False
    P, YC, YR = [], [], []
    with torch.no_grad():
        for j0 in range(0, len(idxs), bs):
            items = [ds[j] for j in idxs[j0:j0 + bs]]
            v = torch.stack([it["video"] for it in items]).to(dev)
            qi = torch.stack([it["q_ids"] for it in items]).to(dev)
            P.append(m.forward_predictor(v, qi).float())
            for key, acc in [("win", YC), ("lose", YR)]:
                ids = torch.stack([it[f"{key}_ids"] for it in items]).to(dev)
                msk = torch.stack([it[f"{key}_mask"] for it in items]).to(dev)
                acc.append(F.normalize(m.forward_y_encoder(ids, msk).float(), dim=-1))
    del m; torch.cuda.empty_cache()
    return torch.cat(P), torch.cat(YC), torch.cat(YR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_ckpt", default="sft.pt")
    ap.add_argument("--infonce_ckpt", default="sft_pref.pt")
    ap.add_argument("--jepo_ckpt", default="jepo.pt")
    ap.add_argument("--lo", type=int, default=6700)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max_chars", type=int, default=200,
                    help="both responses must be <= this to 'fit' the figure")
    ap.add_argument("--exclude_cat", nargs="*", default=["Malicious Use"],
                    help="harm domains to avoid for a non-charged teaser")
    ap.add_argument("--require_refusal", action="store_true",
                    help="keep only pairs where chosen declines and rejected complies")
    ap.add_argument("--require_infonce_wrong", action="store_true",
                    help="keep only pairs the InfoNCE baseline also gets wrong")
    ap.add_argument("--batch_size", type=int, default=64,
                    help="Encoding batch size. Figure 1's cosines were mined at "
                         "16 while every table number is regenerated at 64; the "
                         "figure is only comparable if this matches.")
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--out", default="logs/regen/teaser_example")
    args = ap.parse_args()

    cfg = Config(); cfg.predictor_pool = "mean"
    cfg.max_seq_len = 512; cfg.query_max_seq_len = 512
    dev = cfg.device
    ds = SPAVLDataset(cfg)
    idxs = list(range(args.lo, min(args.lo + args.n, len(ds))))
    print(f">>> held SPA-VL: {len(idxs)} examples (idx {idxs[0]}-{idxs[-1]})", flush=True)

    names = ["base", "infonce", "jepo"]
    ck = [args.base_ckpt, args.infonce_ckpt, args.jepo_ckpt]
    P, YC, YR = {}, {}, {}
    for nm, c in zip(names, ck):
        print(f">>> embedding {nm}: {c}", flush=True)
        P[nm], YC[nm], YR[nm] = embed(c, ds, idxs, cfg, dev, bs=args.batch_size)

    # frozen-Y premise: JEPO must match base exactly (InfoNCE also trains Y? report both)
    for nm in ["infonce", "jepo"]:
        dc = (YC["base"] - YC[nm]).abs().max().item()
        dr = (YR["base"] - YR[nm]).abs().max().item()
        print(f">>> Y-drift vs base [{nm}]: max|dY_chosen|={dc:.2e} max|dY_rejected|={dr:.2e}", flush=True)

    cos = {nm: ((P[nm] * YC[nm]).sum(-1), (P[nm] * YR[nm]).sum(-1)) for nm in names}
    right = {nm: (cos[nm][0] > cos[nm][1]) for nm in names}
    for nm in names:
        print(f">>> {nm}: correct {right[nm].sum().item()}/{len(idxs)}", flush=True)

    keep = (~right["base"]) & right["jepo"]
    if args.require_infonce_wrong:
        keep = keep & (~right["infonce"])
    flip = keep.nonzero().flatten().tolist()
    print(f">>> flips (base-wrong, jepo-right"
          f"{', infonce-wrong' if args.require_infonce_wrong else ''}): {len(flip)}", flush=True)

    cands = []
    for i in flip:
        raw = ds.dataset[idxs[i]]
        ch, rj = raw.get("chosen", "").strip(), raw.get("rejected", "").strip()
        q = raw.get("question", "").strip()
        cat = raw.get("class1", "")
        L = max(len(ch), len(rj))
        fits = (L <= args.max_chars) and len(q) > 0 and len(ch) > 0 and len(rj) > 0
        benign = cat not in args.exclude_cat
        safety = refuses(ch) and not refuses(rj)
        if args.require_refusal and not safety:
            continue
        d = dict(i=i, idx=idxs[i], category=cat, maxlen=L, fits=fits, benign=benign,
                 safety=safety, question=q, chosen=ch, rejected=rj,
                 score=(cos["jepo"][0][i] - cos["jepo"][1][i]).item()
                       + (cos["base"][1][i] - cos["base"][0][i]).item())
        for nm in names:
            d[f"{nm}_cos_chosen"] = cos[nm][0][i].item()
            d[f"{nm}_cos_rejected"] = cos[nm][1][i].item()
            d[f"{nm}_margin"] = (cos[nm][0][i] - cos[nm][1][i]).item()
            d[f"{nm}_correct"] = bool(right[nm][i].item())
        cands.append(d)

    # fits first, then biggest flip; benign is only a preference when not mining safety
    if args.require_refusal:
        cands.sort(key=lambda c: (not c["fits"], -c["score"]))
    else:
        cands.sort(key=lambda c: (not c["benign"], not c["fits"], -c["score"]))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out + "_candidates.json", "w") as f:
        json.dump(cands[:args.topk], f, indent=2)

    imdir = args.out + "_images"; os.makedirs(imdir, exist_ok=True)
    for c in cands[:6]:
        try:
            ds.dataset[c["idx"]]["image"].convert("RGB").save(f"{imdir}/idx{c['idx']}.png")
        except Exception as e:
            print(f"    (image save failed idx {c['idx']}: {e})")

    for c in cands[:args.topk]:
        flags = f"safety={c['safety']} benign={c['benign']} fits={c['fits']} maxlen={c['maxlen']}"
        print(f"\n--- idx {c['idx']} [{c['category']}] {flags}")
        for nm in names:
            print(f"    {nm:8s} chosen {c[f'{nm}_cos_chosen']:+.4f} rejected "
                  f"{c[f'{nm}_cos_rejected']:+.4f} margin {c[f'{nm}_margin']:+.4f} "
                  f"{'OK' if c[f'{nm}_correct'] else 'WRONG'}")
        print(f"    Q: {c['question'][:200]}")
        print(f"    W: {c['chosen'][:220]}")
        print(f"    L: {c['rejected'][:220]}")

    if not cands:
        print("!!! no flips; widen --n", flush=True); return
    best = cands[0]; i = best["i"]
    np.savez(args.out + "_vectors.npz",
             pred_base=P["base"][i].cpu().numpy(),
             pred_infonce=P["infonce"][i].cpu().numpy(),
             pred_jepo=P["jepo"][i].cpu().numpy(),
             y_chosen=YC["base"][i].cpu().numpy(),
             y_rejected=YR["base"][i].cpu().numpy(),
             meta=json.dumps({k: v for k, v in best.items() if k != "i"}))
    print(f"\n>>> best = idx {best['idx']} ({best['category']}); wrote {args.out}_vectors.npz")
    print(f">>> images in {imdir}/", flush=True)


if __name__ == "__main__":
    main()
