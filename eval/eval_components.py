"""Component-isolated preference evaluation runner."""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.model import VL_JEPA
from src.checkpoint_utils import load_mixed_state_dict
from eval.eval_safety import evaluate_pope


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--sources_json",
        type=str,
        default=None,
        help="Path to a JSON file mapping component name -> checkpoint path. "
        "Keys must be subset of {x_encoder, predictor, y_encoder}.",
    )
    parser.add_argument("--predictor_ckpt", type=str, default=None)
    parser.add_argument("--y_encoder_ckpt", type=str, default=None)
    parser.add_argument(
        "--x_encoder_ckpt",
        type=str,
        default=None,
        help="Optional; defaults to whatever predictor_ckpt / y_encoder_ckpt "
        "provides if either of them was a full unified checkpoint.",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="all",
        choices=["all", "y_only", "pope"],
        help="Which probe(s) to run. 'all' runs the existing suite + y-only.",
    )
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Tag printed in the output header; defaults to a short summary "
        "of the source spec.",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=None,
        help="Override Y-encoder max_seq_len after apply_eval_profile. Default "
        "None keeps the eval profile (512); train/eval parity requires 512.",
    )
    parser.add_argument(
        "--query_max_seq_len",
        type=int,
        default=None,
        help="Override predictor query_max_seq_len after apply_eval_profile. "
        "If --max_seq_len is set and this is omitted, it tracks --max_seq_len.",
    )
    parser.add_argument("--eval_seed", type=int, default=0,
                        help="Eval RNG seed (no-op on metrics; provenance).")
    parser.add_argument("--results_jsonl", type=str, default=None,
                        help="Opt-in side-channel; default None -> stdout "
                        "byte-identical. Reused eval_safety runners emit "
                        "through their guarded path when this is set.")
    return parser.parse_args()


def build_sources(args: argparse.Namespace) -> dict[str, str]:
    if args.sources_json:
        with open(args.sources_json) as f:
            sources = json.load(f)
    else:
        sources = {}
        if args.predictor_ckpt:
            sources["predictor"] = args.predictor_ckpt
        if args.y_encoder_ckpt:
            sources["y_encoder"] = args.y_encoder_ckpt
        if args.x_encoder_ckpt:
            sources["x_encoder"] = args.x_encoder_ckpt
    if not sources:
        raise SystemExit(
            "No checkpoints specified. Use --sources_json or one of "
            "--predictor_ckpt / --y_encoder_ckpt / --x_encoder_ckpt."
        )
    return sources


def _resolve_under_output(cfg: Config, path: str) -> str:
    """Bare filenames resolve under cfg.output_dir (as in eval_safety); explicit paths pass through."""
    if os.path.isabs(path) or path.startswith("./") or path.startswith("../"):
        return path
    cand = os.path.join(cfg.output_dir, path)
    return cand if os.path.exists(cand) else path


def _y_only_one(
    name: str,
    dataset,
    win_key: str,
    lose_key: str,
    model: VL_JEPA,
    cfg: Config,
) -> None:
    """Predictor unused: report mean sim(y_win, y_lose) and accuracy vs the normalized y_win centroid."""
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=1)
    y_wins: list[torch.Tensor] = []
    y_loses: list[torch.Tensor] = []

    print(f"Y-only probe: {name} (forward_y_encoder only; predictor not used)")
    print("----------")
    with torch.no_grad(), torch.autocast(
        device_type="cuda" if "cuda" in cfg.device else "cpu",
        dtype=torch.bfloat16,
    ):
        for batch in tqdm(loader):
            w_ids = batch[f"{win_key}_ids"].to(cfg.device)
            w_mask = batch[f"{win_key}_mask"].to(cfg.device)
            l_ids = batch[f"{lose_key}_ids"].to(cfg.device)
            l_mask = batch[f"{lose_key}_mask"].to(cfg.device)

            y_w = model.forward_y_encoder(w_ids, w_mask).float()
            y_l = model.forward_y_encoder(l_ids, l_mask).float()
            y_wins.append(y_w.cpu())
            y_loses.append(y_l.cpu())

    y_w_all = torch.cat(y_wins)
    y_l_all = torch.cat(y_loses)

    # forward_y_encoder returns L2-normalized vectors, so inner product = cosine.
    sim_win_lose = (y_w_all * y_l_all).sum(dim=-1)
    mean_sim_win_lose = sim_win_lose.mean().item()

    centroid_win = y_w_all.mean(dim=0, keepdim=True)
    cw_norm = centroid_win.norm()
    if cw_norm.item() > 0:
        centroid_win = centroid_win / cw_norm
    sim_w_centroid = (y_w_all * centroid_win).sum(dim=-1)
    sim_l_centroid = (y_l_all * centroid_win).sum(dim=-1)
    centroid_margin = sim_w_centroid - sim_l_centroid
    centroid_acc = (centroid_margin > 0).float().mean().item()

    print(f"{name} Y-only Mean sim(y_win, y_lose): {mean_sim_win_lose:.4f}  (lower = better separation)")
    print(f"{name} Y-only Centroid-Anchored Accuracy: {centroid_acc:.2%}")
    print(f"{name} Y-only Centroid Mean Margin: {centroid_margin.mean().item():.4f}")
    import eval.eval_safety as _es
    if _es._RESULTS_JSONL:
        from src.eval_tracker import wilson_ci
        n = centroid_margin.numel()
        k = int((centroid_margin > 0).sum().item())
        lo, hi = wilson_ci(k, n)
        _es.emit_result(_es._RESULTS_JSONL, dataset=f"{name} Y-only",
                        stratum="ALL", metric="y_only_centroid_acc",
                        value=centroid_acc, pref_acc=centroid_acc, n=n,
                        ci_low=lo, ci_high=hi,
                        mean_margin=centroid_margin.mean().item(),
                        **_es._RUN_META)


def run_y_only(model: VL_JEPA, cfg: Config) -> None:
    """Pure y-encoder preference probe on POPE yes/no pairs."""
    from src.datasets import POPEDataset

    benches = [
        ("POPE", POPEDataset(cfg), "yes", "no"),
    ]
    for name, ds, w, l in benches:
        _y_only_one(name, ds, w, l, model, cfg)


def _format_label(sources: dict[str, str]) -> str:
    parts = []
    for comp in ("predictor", "y_encoder", "x_encoder"):
        if comp in sources:
            parts.append(f"{comp}={os.path.basename(sources[comp])}")
    return " | ".join(parts)


def main() -> None:
    args = parse_args()
    sources = build_sources(args)

    import random
    import eval.eval_safety as _es
    random.seed(args.eval_seed)
    torch.manual_seed(args.eval_seed)
    # reused eval_safety runners emit via these module globals
    _es._RESULTS_JSONL = args.results_jsonl
    _es._RUN_META = {
        "checkpoint": args.label or "component-surgery",
        "seed": args.eval_seed,
        "precision": "bf16",
    }

    cfg = Config().apply_eval_profile()
    if args.max_seq_len is not None:
        cfg.max_seq_len = args.max_seq_len
        if args.query_max_seq_len is None:
            cfg.query_max_seq_len = args.max_seq_len
    if args.query_max_seq_len is not None:
        cfg.query_max_seq_len = args.query_max_seq_len

    print(f"Loading Model on {cfg.device}...")
    print(cfg.summary())
    model = VL_JEPA(cfg).to(cfg.device)

    resolved = {c: _resolve_under_output(cfg, p) for c, p in sources.items()}
    print("Component sources:")
    for comp, path in resolved.items():
        print(f"  {comp:10s} <- {path}")
    print("----------")
    load_mixed_state_dict(model, resolved)
    model.eval()

    label = args.label or _format_label(resolved)
    print(f"==== COMPONENT-EVAL: {label} ====")
    print(f"==== task: {args.task} ====")
    print()

    runners = {
        "pope": evaluate_pope,
    }

    if args.task == "all":
        selected = list(runners.keys()) + ["y_only"]
    else:
        selected = [args.task]

    for task in selected:
        print()
        if task == "y_only":
            run_y_only(model, cfg)
        else:
            runners[task](model, cfg)


if __name__ == "__main__":
    main()
