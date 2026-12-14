"""Gradient entanglement between the chosen and rejected terms, set ENT_CKPT and ENT_SOURCE to choose what to measure."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from src.config import Config
from src.model import VL_JEPA
from src.datasets import (VLFeedbackPrefDataset, SPAVLDataset, RLHFDataset,
                          LLaVARLHFDataset, MMRLHFDataset)

CKPT = os.environ.get("ENT_CKPT")
if not CKPT:
    raise SystemExit("set ENT_CKPT to the base checkpoint to measure on "
                     "(the paper reports the SFT base)")
N = int(os.environ.get("ENT_N", "1024"))
# pairs per gradient, the paper uses 1
SUB = int(os.environ.get("ENT_SUB", "1"))
SOURCE = os.environ.get("ENT_SOURCE", "vlfeedback")
SRC = {"vlfeedback": lambda c: VLFeedbackPrefDataset(c, split="train", firewall=True, held_split="held"),
       "spavl":      lambda c: SPAVLDataset(c),
       "rlhfv":      lambda c: RLHFDataset(c, split="train", firewall=True, held_split="held"),
       "llavarlhf":  lambda c: LLaVARLHFDataset(c, split="train", firewall=True, held_split="held"),
       # MM-RLHF has no held split, so this uses its training pairs
       "mmrlhf":     lambda c: MMRLHFDataset(c, split="train", firewall=True,
                                             id_prefix_drop=("cauldron/",), image_prefix_drop=("safety/",), cap=10000)}[SOURCE]

# load model
cfg = Config(); cfg.max_seq_len = 512; cfg.query_max_seq_len = 512
dev = cfg.device
model = VL_JEPA(cfg).to(dev); model.load_state_dict(torch.load(os.path.join(cfg.output_dir, CKPT), map_location=dev))

for p in model.parameters():
    p.requires_grad = False
# only the Predictor layers, without the token embedding
pred_params = [p for n, p in model.named_parameters()
               if "predictor" in n and "embed" not in n.lower()]
for p in pred_params:
    p.requires_grad = True
print(f">>> {CKPT}  predictor params with grad: {sum(p.numel() for p in pred_params)/1e6:.1f}M")


# gradient with respect to the Predictor
def grad_vec(scalar, retain):
    g = torch.autograd.grad(scalar, pred_params, retain_graph=retain, allow_unused=True)
    return [x if x is not None else torch.zeros_like(p) for x, p in zip(g, pred_params)]


# cosine between two gradients, and their norms
def cos_and_norms(gc, gr):
    dot = sum((a * b).sum() for a, b in zip(gc, gr))
    nc = sum((a * a).sum() for a in gc).sqrt()
    nr = sum((b * b).sum() for b in gr).sqrt()
    return float(dot / (nc * nr + 1e-12)), float(nc), float(nr)


ds = SRC(cfg)
loader = DataLoader(ds, batch_size=SUB, shuffle=False, num_workers=2)
rows = []  # (overlap, E, norm_c, norm_r)
seen = 0
for b in loader:
    v, q = b["video"].to(dev), b["q_ids"].to(dev)
    wi, wm = b["win_ids"].to(dev), b["win_mask"].to(dev)
    li, lm = b["lose_ids"].to(dev), b["lose_mask"].to(dev)
    pred = F.normalize(model.forward_predictor(v, q).float(), dim=-1)
    yc = F.normalize(model.forward_y_encoder(wi, wm).float(), dim=-1)
    yr = F.normalize(model.forward_y_encoder(li, lm).float(), dim=-1)
    # how similar the two responses are
    overlap = (yc * yr).sum(-1).mean().item()
    # pull toward chosen, push away from rejected
    L_c = -(pred * yc.detach()).sum(-1).mean()
    L_r = (pred * yr.detach()).sum(-1).mean()
    gc = [x.clone() for x in grad_vec(L_c, retain=True)]  # graph is needed again below
    gr = grad_vec(L_r, retain=False)
    e, nc, nr = cos_and_norms(gc, gr)
    rows.append((overlap, e, nc, nr))
    del gc, gr, pred, yc, yr, L_c, L_r
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    seen += v.shape[0]
    if seen >= N:
        break

import statistics as st
ov = [r[0] for r in rows]; en = [r[1] for r in rows]
# rho = cos(g_w, g_l) and ratio = |g_w| / |g_l|, the sign flips because gr is the gradient of +s_l
rho = [-r[1] for r in rows]
ratio = [r[2] / (r[3] + 1e-12) for r in rows]
# one step along g_w - g_l changes the scores by
#   s_w: |g_w|^2 - g_w.g_l > 0  when ratio > rho
#   s_l: g_w.g_l - |g_l|^2 < 0  when ratio < 1 / rho
# so inside the band [rho, 1 / rho] the chosen score goes up and the rejected one goes down
in_band = [1 if (rh <= rt <= 1.0 / max(rh, 1e-6)) else 0 for rh, rt in zip(rho, ratio)]
# Pearson correlation between overlap and entanglement
mo, me = st.mean(ov), st.mean(en)
cov = sum((o - mo) * (e - me) for o, e in zip(ov, en))
r = cov / ((sum((o - mo) ** 2 for o in ov) ** 0.5) * (sum((e - me) ** 2 for e in en) ** 0.5) + 1e-12)
print(f"\n>>> {SOURCE}  n_estimates={len(rows)} ({SUB}/est)")
print(f"    mean overlap cos(y_c,y_r) = {mo:.3f}")
print(f"    mean param-gradient entanglement E = cos(g_c,g_r) = {me:.3f}  (std {st.pstdev(en):.3f})")
print(f"    reward-grad cosine rho = -E              = {st.mean(rho):.3f}")
print(f"    grad-norm ratio ||g_w||/||g_l||          = {st.mean(ratio):.3f}  (std {st.pstdev(ratio):.3f})")
print(f"    safe band for ratio [rho, 1/rho]         = [{st.mean(rho):.3f}, {1.0/max(st.mean(rho),1e-6):.3f}]")
print(f"    symmetric update IN safe band  = {100*st.mean(in_band):.1f}% of estimates")
print(f"    Pearson r(overlap, E) = {r:+.3f}")
# same check for one row
def _band(row):
    rh = -row[1]; rt = row[2] / (row[3] + 1e-12)
    return 1 if (rh <= rt <= 1.0 / max(rh, 1e-6)) else 0
# compare the lowest and highest third by overlap
order = sorted(rows)
k = max(1, len(order) // 3)
lo, hi = order[:k], order[-k:]
print(f"    low-overlap  (cos~{st.mean([x[0] for x in lo]):.2f}):  E={st.mean([x[1] for x in lo]):.3f}"
      f"  in_band={100*st.mean([_band(x) for x in lo]):.0f}%")
print(f"    high-overlap (cos~{st.mean([x[0] for x in hi]):.2f}):  E={st.mean([x[1] for x in hi]):.3f}"
      f"  in_band={100*st.mean([_band(x) for x in hi]):.0f}%")
