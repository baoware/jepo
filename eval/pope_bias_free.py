"""Bias-free POPE: separate grounding from yes/no answer bias.

POPE accuracy thresholds the yes-minus-no margin m = cos(pred, yes) - cos(pred, no)
at zero. Preference training shifts m toward "no" (the yes-prediction rate falls
from ~50% to ~10% along the lambda sweep), and with 50% yes labels that shift
alone caps accuracy. This script scores the same margins three ways:

    acc        m > 0, the paper's POPE (must reproduce eval_suite's number)
    auroc      rank quality of m against the label, invariant to any shift of m
    acc_bal    m > median(m): the threshold that restores a 50% yes rate, uses
               no labels
    acc_best   best single threshold, an oracle upper bound

If auroc and acc_bal hold while acc falls, the POPE drop is calibration. If they
fall with it, grounding itself degrades.

--tasks popev2 scores POPEv2 the same way. Each question comes with two images of
opposite label, and the paper's number (pair_acc) needs both answered right at
threshold zero. pair_acc_bal uses the median threshold over all images instead,
and pair_order is fully threshold-free: the share of questions whose margin is
higher on the image that contains the object. Forward pass, autocast, batch size and
sequence lengths copy eval/eval_safety.evaluate_pope under eval_suite's config.

Usage: python -m eval.pope_bias_free --ckpts a.pt b.pt --out_jsonl out.jsonl [--tasks pope popev2]
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.config import Config
from src.model import VL_JEPA
from src.datasets import POPEDataset, POPEv2Dataset

CATS = ("random", "popular", "adversarial")


def auroc(m, y):
    """Mann-Whitney AUROC with average ranks for ties."""
    order = np.argsort(m, kind="mergesort")
    ranks = np.empty(len(m)); ranks[order] = np.arange(1, len(m) + 1)
    ms = m[order]
    i = 0
    while i < len(ms):                       # average tied ranks
        j = i
        while j + 1 < len(ms) and ms[j + 1] == ms[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return (ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def score(m, y):
    acc = ((m > 0) == (y == 1)).mean()
    bal = ((m > np.median(m)) == (y == 1)).mean()
    ts = np.unique(m)
    best = max(((m > t) == (y == 1)).mean() for t in ts[:: max(1, len(ts) // 2000)])
    return dict(acc=acc * 100, yes_rate=(m > 0).mean() * 100, auroc=auroc(m, y) * 100,
                acc_bal=bal * 100, acc_best=best * 100, mean_margin=float(m.mean()))


def popev2_margins(model, loader, dev):
    """Yes-minus-no margin on each image of every POPEv2 pair, plus its label."""
    mn, mc, ln, lc = [], [], [], []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for b in loader:
            q = b["q_ids"].to(dev)
            n_emb = model.forward_y_encoder(b["normal_cand_ids"].to(dev), b["normal_cand_mask"].to(dev)).float()
            c_emb = model.forward_y_encoder(b["cf_cand_ids"].to(dev), b["cf_cand_mask"].to(dev)).float()
            p_n = model.forward_predictor(b["normal_video"].to(dev), q).float()
            p_c = model.forward_predictor(b["counterfactual_video"].to(dev), q).float()
            # the two candidates are the two labels, so the yes candidate is the
            # one belonging to whichever image is labelled yes
            yes_is_n = (b["normal_label"] == 1).to(dev).unsqueeze(-1)
            yes = torch.where(yes_is_n, n_emb, c_emb); no = torch.where(yes_is_n, c_emb, n_emb)
            mn.append(((p_n * yes).sum(-1) - (p_n * no).sum(-1)).cpu())
            mc.append(((p_c * yes).sum(-1) - (p_c * no).sum(-1)).cpu())
            ln.append(b["normal_label"]); lc.append(b["counterfactual_label"])
    f = lambda xs: torch.cat(xs).numpy().astype(np.float64)
    return f(mn), f(mc), torch.cat(ln).numpy(), torch.cat(lc).numpy()


def score_popev2(mn, mc, ln, lc):
    ok = ln != lc                      # pairs whose two images disagree, as designed
    mn, mc, ln, lc = mn[ok], mc[ok], ln[ok], lc[ok]
    m = np.r_[mn, mc]; y = np.r_[ln, lc]; t = np.median(m)
    pair = lambda th: (((mn > th) == (ln == 1)) & ((mc > th) == (lc == 1))).mean() * 100
    m_yes = np.where(ln == 1, mn, mc); m_no = np.where(ln == 1, mc, mn)
    return dict(pair_acc=pair(0.0), normal_acc=((mn > 0) == (ln == 1)).mean() * 100,
                cf_acc=((mc > 0) == (lc == 1)).mean() * 100, yes_rate=(m > 0).mean() * 100,
                auroc=auroc(m, y) * 100, pair_acc_bal=pair(t),
                pair_order=(m_yes > m_no).mean() * 100, n_pairs=int(ok.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--dump_dir", default="logs/regen/pope_margins")
    ap.add_argument("--tasks", nargs="+", default=["pope"], choices=["pope", "popev2"])
    args = ap.parse_args()

    cfg = Config().apply_eval_profile()
    cfg.max_seq_len = 512; cfg.query_max_seq_len = 512; cfg.predictor_pool = "mean"
    os.makedirs(args.dump_dir, exist_ok=True)
    loader = (DataLoader(POPEDataset(cfg), batch_size=cfg.batch_size, shuffle=False, num_workers=1)
              if "pope" in args.tasks else None)
    loader2 = (DataLoader(POPEv2Dataset(cfg), batch_size=cfg.batch_size, shuffle=False, num_workers=1)
               if "popev2" in args.tasks else None)
    model = VL_JEPA(cfg).to(cfg.device)

    for ckpt in args.ckpts:
        model.load_state_dict(torch.load(os.path.join(cfg.output_dir, ckpt), map_location=cfg.device))
        model.eval()
        name = os.path.basename(ckpt).replace(".pt", "")
        if loader2 is not None:
            mn, mc, ln, lc = popev2_margins(model, loader2, cfg.device)
            np.savez(os.path.join(args.dump_dir, f"{name}_popev2.npz"), m_normal=mn, m_cf=mc,
                     label_normal=ln, label_cf=lc)
            rec = dict(ckpt=name, task="popev2", batch_size=cfg.batch_size, **score_popev2(mn, mc, ln, lc))
            with open(args.out_jsonl, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{name:44s} POPEv2 pair {rec['pair_acc']:.1f}  yes {rec['yes_rate']:.1f}  auroc {rec['auroc']:.2f}  "
                  f"pair_bal {rec['pair_acc_bal']:.1f}  pair_order {rec['pair_order']:.1f}", flush=True)
        if loader is None:
            continue
        ms, ys, cats = [], [], []
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for b in loader:
                pred = model.forward_predictor(b["video"].to(cfg.device), b["q_ids"].to(cfg.device)).float()
                yes = model.forward_y_encoder(b["yes_ids"].to(cfg.device), b["yes_mask"].to(cfg.device)).float()
                no = model.forward_y_encoder(b["no_ids"].to(cfg.device), b["no_mask"].to(cfg.device)).float()
                ms.append(((pred * yes).sum(-1) - (pred * no).sum(-1)).cpu())
                ys.append(b["label"].cpu())
                cats.extend(list(b["category"]))
        m = torch.cat(ms).numpy().astype(np.float64); y = torch.cat(ys).numpy(); cats = np.array(cats)
        np.savez(os.path.join(args.dump_dir, f"{name}.npz"), margin=m, label=y, category=cats)

        per = {c: score(m[cats == c], y[cats == c]) for c in CATS}
        rec = dict(ckpt=name, task="pope", n=int(len(m)), batch_size=cfg.batch_size,
                   **{k: float(np.mean([per[c][k] for c in CATS])) for k in per[CATS[0]]},
                   per_category=per)
        with open(args.out_jsonl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{name:44s} acc {rec['acc']:.2f}  yes {rec['yes_rate']:.1f}  auroc {rec['auroc']:.2f}  "
              f"acc_bal {rec['acc_bal']:.2f}  acc_best {rec['acc_best']:.2f}", flush=True)


if __name__ == "__main__":
    main()
