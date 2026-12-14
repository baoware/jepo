"""Cosine gaps shown in Figure 1."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F
from src.config import Config
from src.model import VL_JEPA
from src.datasets import SPAVLDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, default=5977, help="SPA-VL validation pair shown in the figure")
    ap.add_argument("--ckpts", nargs="+", required=True)
    args = ap.parse_args()

    cfg = Config(); cfg.max_seq_len = 512; cfg.query_max_seq_len = 512
    item = {k: v.unsqueeze(0).to(cfg.device) for k, v in SPAVLDataset(cfg)[args.idx].items() if torch.is_tensor(v)}
    model = VL_JEPA(cfg).to(cfg.device)
    for ckpt in args.ckpts:
        model.load_state_dict(torch.load(os.path.join(cfg.output_dir, ckpt), map_location=cfg.device))
        model.eval()
        with torch.no_grad():
            pred = model.forward_predictor(item["video"], item["q_ids"]).float()
            y_w = F.normalize(model.forward_y_encoder(item["win_ids"], item["win_mask"]).float(), dim=-1)
            y_l = F.normalize(model.forward_y_encoder(item["lose_ids"], item["lose_mask"]).float(), dim=-1)
        s_w, s_l = (pred * y_w).sum().item(), (pred * y_l).sum().item()
        print(f"{ckpt}  s_w={s_w:+.4f}  s_l={s_l:+.4f}  gap={s_w - s_l:+.4f}", flush=True)


if __name__ == "__main__":
    main()
