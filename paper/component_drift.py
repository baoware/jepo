"""Per-module weight drift vs a base checkpoint: relative L2 ||W-W0||/||W0|| and share of changed elements, in fp32.

Usage: python -m paper.component_drift BASE.pt CKPT.pt [CKPT.pt ...]
"""
import collections, sys, torch

def sd(p):
    s = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
    for k in ("model_state_dict", "state_dict", "model"):
        if isinstance(s, dict) and k in s and isinstance(s[k], dict):
            return s[k]
    return s

base = sd(sys.argv[1])
for ck in sys.argv[2:]:
    cur = sd(ck)
    num, den, chg, tot = (collections.defaultdict(float) for _ in range(4))
    dt = {}
    for k, w0 in base.items():
        if k not in cur or not torch.is_tensor(w0) or not w0.is_floating_point():
            continue
        g = k.split(".")[0]
        w1 = cur[k]
        dt[g] = str(w1.dtype).replace("torch.", "")
        a, b = w0.float(), w1.float()
        num[g] += (b - a).pow(2).sum().item(); den[g] += a.pow(2).sum().item()
        chg[g] += (b != a).sum().item(); tot[g] += a.numel()
    print(f"== {ck}")
    for g in sorted(tot):
        print(f"   {g:22s} {dt[g]:9s} rel_L2 {(num[g] / max(den[g], 1e-30)) ** 0.5:.3e}  "
              f"changed {100 * chg[g] / tot[g]:6.2f}% of {int(tot[g]):,}")
