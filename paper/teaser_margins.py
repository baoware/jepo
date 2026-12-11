"""Print the Fig.1 teaser cosine gaps for one held SPA-VL index across checkpoints (camera-ready recheck)."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper.teaser_example import embed
from src.config import Config
from src.datasets import SPAVLDataset

ap = argparse.ArgumentParser()
ap.add_argument("--idx", type=int, default=5977)
ap.add_argument("--ckpts", nargs="+", required=True)
a = ap.parse_args()
cfg = Config(); cfg.predictor_pool = "mean"; cfg.max_seq_len = 512; cfg.query_max_seq_len = 512
ds = SPAVLDataset(cfg)
for c in a.ckpts:
    P, YC, YR = embed(c, ds, [a.idx], cfg, cfg.device, bs=1)
    sw, sl = (P * YC).sum(-1).item(), (P * YR).sum(-1).item()
    print(f"{c}\tidx={a.idx}\ts_w={sw:+.4f}\ts_l={sl:+.4f}\tdelta={sw - sl:+.4f}", flush=True)
