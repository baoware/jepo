"""Two-way preference accuracy, and retrieval of the chosen response from a pool of all chosen responses."""
from __future__ import annotations
import argparse, os, sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import Config
from src.model import VL_JEPA
from src.datasets import (RLHFDataset, VLFeedbackPrefDataset, SPAVLDataset,
                          LLaVARLHFDataset, MMRLHFDataset)

# held-out splits only
SOURCES = {
    "rlhfv":      lambda c: RLHFDataset(c, split="train", firewall=True, held_split="held"),
    "vlfeedback": lambda c: VLFeedbackPrefDataset(c, split="train", firewall=True, held_split="held"),
    "spavl":      lambda c: SPAVLDataset(c),
    "llavarlhf":  lambda c: LLaVARLHFDataset(c, split="train", firewall=True, held_split="held"),
    # safety rows, never used in training
    "mmrlhf_safety": lambda c: MMRLHFDataset(c, split="train", firewall=True,
                                             id_prefix_drop=("cauldron/",), image_prefix_only="safety/"),
}


# embed n examples: predictions, chosen, rejected
@torch.no_grad()
def embed(model, ds, cfg, n):
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=4)
    P, C, R = [], [], []
    for b in tqdm(loader, desc=ds.__class__.__name__):
        with torch.autocast(device_type="cuda" if "cuda" in cfg.device else "cpu", dtype=torch.bfloat16):
            pred = F.normalize(model.forward_predictor(b["video"].to(cfg.device),
                                                       b["q_ids"].to(cfg.device)).float(), dim=-1)
            yc = F.normalize(model.forward_y_encoder(b["win_ids"].to(cfg.device),
                                                     b["win_mask"].to(cfg.device)).float(), dim=-1)
            yr = F.normalize(model.forward_y_encoder(b["lose_ids"].to(cfg.device),
                                                     b["lose_mask"].to(cfg.device)).float(), dim=-1)
        P.append(pred.cpu()); C.append(yc.cpu()); R.append(yr.cpu())
        if sum(x.shape[0] for x in P) >= n:
            break
    return torch.cat(P)[:n], torch.cat(C)[:n], torch.cat(R)[:n]


# rank of the correct response = 1 + number of responses with a higher score
def ranks_of_gold(sim, gold_idx):
    gold_score = sim.gather(1, gold_idx[:, None])
    return (sim > gold_score).sum(1) + 1


# recall@k = share of ranks <= k, MRR = mean of 1 / rank
def report(name, rank, pool_size):
    rank = rank.float()
    r1 = (rank <= 1).float().mean().item() * 100
    r5 = (rank <= 5).float().mean().item() * 100
    r10 = (rank <= 10).float().mean().item() * 100
    mrr = (1.0 / rank).mean().item()
    med = rank.median().item()
    print(f"   {name:10s} pool={pool_size:5d}  R@1={r1:5.1f}  R@5={r5:5.1f}  "
          f"R@10={r10:5.1f}  MRR={mrr:.3f}  medrank={med:.0f}  "
          f"(chance R@1={100/pool_size:.2f})")
    return dict(pool=pool_size, r1=r1, r5=r5, r10=r10, mrr=mrr, medrank=med)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--sources", nargs="+", default=["vlfeedback", "spavl"])
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--max_seq_len", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=None,
                    help="embedding batch (default: cfg.batch_size, the training batch)")
    args = ap.parse_args()

    cfg = Config()
    cfg.max_seq_len = args.max_seq_len; cfg.query_max_seq_len = args.max_seq_len
    if args.batch_size:
        cfg.batch_size = args.batch_size

    for ckpt in args.ckpts:
        # load model
        model = VL_JEPA(cfg).to(cfg.device); model.eval()
        model.load_state_dict(torch.load(os.path.join(cfg.output_dir, ckpt),
                                         map_location=cfg.device))
        print(f"\n==== {ckpt} ====")
        for src in args.sources:
            ds = SOURCES[src](cfg)
            P, C, R = embed(model, ds, cfg, args.n)
            Q = P.shape[0]
            gold = torch.arange(Q)
            # two-way preference accuracy: share of pairs with s_w > s_l
            acc2 = (((P * C).sum(1)) > ((P * R).sum(1))).float().mean().item() * 100
            print(f"  [{src}]  N={Q}  2-way pref acc = {acc2:.1f}")
            # open-pool retrieval
            report("all", ranks_of_gold(P @ C.T, gold), Q)
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
