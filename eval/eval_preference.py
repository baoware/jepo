"""Pairwise preference eval: pref_acc = P[sim(pred, y_win) > sim(pred, y_lose)], per category and ALL."""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.model import VL_JEPA
from eval.eval_safety import pairwise_stats


def _apply_control(batch: dict, control: str, cfg: Config) -> dict:
    """Return the batch for the control variant; only 'none' is supported."""
    if control == "none":
        return batch
    raise ValueError(f"Unknown control: {control!r}")


def _score_batch(
    model: VL_JEPA,
    batch: dict,
    cfg: Config,
    control: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (sim_win, sim_lose) for this batch under the given control."""
    win_ids = batch["win_ids"].to(cfg.device)
    win_mask = batch["win_mask"].to(cfg.device)
    lose_ids = batch["lose_ids"].to(cfg.device)
    lose_mask = batch["lose_mask"].to(cfg.device)

    y_win = model.forward_y_encoder(win_ids, win_mask).float()
    y_lose = model.forward_y_encoder(lose_ids, lose_mask).float()

    video = batch["video"].to(cfg.device)
    q_ids = batch["q_ids"].to(cfg.device)
    pred = model.forward_predictor(video, q_ids).float()
    sim_w = (pred * y_win).sum(-1)
    sim_l = (pred * y_lose).sum(-1)
    return sim_w, sim_l


def _evaluate_one(
    name: str,
    dataset,
    model: VL_JEPA,
    cfg: Config,
    control: str,
) -> list[dict]:
    """Run one dataset under one control; return per-category rows."""
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=1,
    )
    sims_w_by_cat: dict[str, list[torch.Tensor]] = defaultdict(list)
    sims_l_by_cat: dict[str, list[torch.Tensor]] = defaultdict(list)

    print(f"Evaluating {name} (control={control})...")
    with torch.no_grad(), torch.autocast(
        device_type="cuda" if "cuda" in cfg.device else "cpu",
        dtype=torch.bfloat16,
    ):
        for batch in tqdm(loader, desc=f"{name}/{control}"):
            batch_eff = _apply_control(batch, control, cfg)
            sim_w, sim_l = _score_batch(model, batch_eff, cfg, control)
            cats = batch["category"]
            sim_w_cpu = sim_w.cpu()
            sim_l_cpu = sim_l.cpu()
            for i, c in enumerate(cats):
                sims_w_by_cat[c].append(sim_w_cpu[i:i + 1])
                sims_l_by_cat[c].append(sim_l_cpu[i:i + 1])

    rows: list[dict] = []
    all_w = torch.cat([t for ts in sims_w_by_cat.values() for t in ts])
    all_l = torch.cat([t for ts in sims_l_by_cat.values() for t in ts])
    pref_acc, mean_margin, mean_w, mean_l, violation = pairwise_stats(all_w, all_l)
    print(
        f"  ALL   n={all_w.numel():4d}  "
        f"pref_acc={pref_acc:.2%}  margin={mean_margin:+.4f}"
    )
    rows.append({
        "dataset": name,
        "control": control,
        "category": "ALL",
        "n": int(all_w.numel()),
        "pref_acc": pref_acc,
        "mean_margin": mean_margin,
        "mean_win": mean_w,
        "mean_lose": mean_l,
        "violation": violation,
    })
    for cat in sorted(sims_w_by_cat.keys()):
        w = torch.cat(sims_w_by_cat[cat])
        l = torch.cat(sims_l_by_cat[cat])
        pref_acc, mean_margin, mean_w, mean_l, violation = pairwise_stats(w, l)
        print(
            f"  {cat[:30]:30s}  n={w.numel():4d}  "
            f"pref_acc={pref_acc:.2%}  margin={mean_margin:+.4f}"
        )
        rows.append({
            "dataset": name,
            "control": control,
            "category": cat,
            "n": int(w.numel()),
            "pref_acc": pref_acc,
            "mean_margin": mean_margin,
            "mean_win": mean_w,
            "mean_lose": mean_l,
            "violation": violation,
        })
    return rows
