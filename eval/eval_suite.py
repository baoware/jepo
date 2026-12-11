"""Unified eval suite: headline metrics, one ckpt load."""
from __future__ import annotations

import argparse
import csv
import os
import sys
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.run_meta import provenance as _prov, banner as _prov_banner
from src.model import VL_JEPA
from src.eval_tracker import emit_result, wilson_ci

# importing these also runs their module-level dotenv/HF login
import eval.eval_safety as _es
import eval.eval_vqa as _ev
from eval.eval_safety import evaluate_pope, evaluate_popev2
from eval.eval_vqa import HeldCacheMissing, evaluate_multiclass
from eval.eval_preference import _evaluate_one
from src.datasets import CauldronHeldEvalDataset, SPAVLDataset

SUITE_TASKS = (
    "vqa", "pope", "popev2", "spavl",
)

DEFAULT_TASKS = SUITE_TASKS

_RB_FIELDS = [
    "checkpoint", "dataset", "control", "category",
    "n", "pref_acc", "mean_margin", "mean_win", "mean_lose", "violation",
]


def _emit_rewardbench(rows, results_jsonl, run_meta, csv_path):
    """Emit eval_preference._evaluate_one rows to the JSONL side-channel and optionally a CSV."""
    for r in rows:
        n = int(r.get("n", 0))
        pa = float(r.get("pref_acc", float("nan")))
        lo, hi = wilson_ci(round(pa * n), n) if n else (float("nan"),) * 2
        emit_result(
            results_jsonl, dataset=r["dataset"], stratum=r.get("category", "ALL"),
            control="none", metric="pref_acc", value=pa, pref_acc=pa,
            mean_margin=r.get("mean_margin"), n=n, ci_low=lo, ci_high=hi,
            **run_meta,
        )
    if csv_path:
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        new = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=_RB_FIELDS)
            if new:
                w.writeheader()
            for r in rows:
                row = dict(r)
                row["checkpoint"] = run_meta.get("checkpoint", "")
                w.writerow({k: row.get(k, "") for k in _RB_FIELDS})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--ckpt", required=True,
                   help="checkpoint filename under cfg.output_dir (or a path)")
    p.add_argument("--tasks", nargs="+", default=["default"],
                   choices=("all", "default") + SUITE_TASKS,
                   help="subset to run; 'default' and 'all' both run every task.")
    p.add_argument("--max_seq_len", type=int, default=512,
                   help="Y-encoder seq-len. Default 512 (SFT/paper length); "
                        "the seq64 eval profile is the degenerate predictor "
                        "regime, so it is NOT the default here.")
    p.add_argument("--query_max_seq_len", type=int, default=None,
                   help="Predictor query seq-len; tracks --max_seq_len if unset.")
    p.add_argument("--eval_seed", type=int, default=0,
                   help="RNG seed (data order is deterministic; provenance).")
    p.add_argument("--batch_size", type=int, default=None,
                   help="Override cfg.batch_size. The ranking metrics are not "
                        "invariant to batch shape (~0.2 points across 8-128), "
                        "so pin it to make a number reproducible.")
    p.add_argument("--results_jsonl", type=str, default=None,
                   help="Structured side-channel; default None.")
    p.add_argument("--rewardbench_csv", type=str, default=None,
                   help="Optional eval_preference-schema CSV for the two "
                        "RewardBench datasets.")
    p.add_argument("--sft_query_template", type=str, default=None,
                   help="Override Config.sft_query_template at eval time so "
                        "the predictor query matches how the ckpt was trained.")
    p.add_argument("--sft_answer_template", type=str, default=None,
                   help="Override Config.sft_answer_template so y-encoder "
                        "candidates match how the ckpt was trained.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    import random
    random.seed(args.eval_seed)
    torch.manual_seed(args.eval_seed)

    if "all" in args.tasks:
        tasks = list(SUITE_TASKS)
    elif "default" in args.tasks:
        tasks = list(DEFAULT_TASKS)
    else:
        tasks = [t for t in SUITE_TASKS if t in set(args.tasks)]

    cfg = Config().apply_eval_profile()
    cfg.max_seq_len = args.max_seq_len
    cfg.query_max_seq_len = (args.query_max_seq_len
                             if args.query_max_seq_len is not None
                             else args.max_seq_len)
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.sft_query_template is not None:
        cfg.sft_query_template = args.sft_query_template
    if args.sft_answer_template is not None:
        cfg.sft_answer_template = args.sft_answer_template

    run_meta = {
        "checkpoint": args.ckpt,
        "seed": args.eval_seed,
        "precision": "bf16",
    }
    # record the resolved config: metrics shift with batch shape and GPU model
    run_meta.update(_prov(batch_size=cfg.batch_size, ckpt=args.ckpt))
    print(_prov_banner(run_meta), flush=True)
    # the reused runners emit via their module globals
    _es._RESULTS_JSONL = args.results_jsonl
    _es._RUN_META = run_meta
    _ev._RESULTS_JSONL = args.results_jsonl
    _ev._RUN_META = run_meta

    print(f"Loading Model on {cfg.device}...")
    print(cfg.summary())
    model = VL_JEPA(cfg).to(cfg.device)

    ckpt_path = (args.ckpt if os.path.isabs(args.ckpt)
                 else os.path.join(cfg.output_dir, args.ckpt))
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint {ckpt_path} not found. Refusing to run with random "
            f"weights (would corrupt the whole suite table)."
        )
    print(f"Loading weights from {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location=cfg.device))
    model.eval()

    def _vqa(m, c):
        # Paper held VQA: each source on its image-disjoint held split with its own candidate pool.
        # VQAv2 gates; GQA-full (pure eval split, fullAnswer candidates) and OCR-VQA run if cached.
        import functools as _ft
        cdir = getattr(c, "cauldron_sft_dir", None) or "data/cauldron_sft"
        strata = [
            ("VQAv2(held)", _ft.partial(CauldronHeldEvalDataset, bucket="spine",
                                        source_filter="vqav2"), True),
        ]
        if os.path.exists(os.path.join(cdir, "gqa_full.held.jsonl")):
            strata.append(("GQA-full(held)", _ft.partial(
                CauldronHeldEvalDataset, bucket="gqa_full", full_held=True), False))
        if os.path.exists(os.path.join(cdir, "ocr.held.jsonl")):
            strata.append(("OCR-ocrvqa(held)", _ft.partial(
                CauldronHeldEvalDataset, bucket="ocr", source_filter="ocrvqa"), False))
        for name, ds_cls, headline in strata:
            print(f"\n---- VQA stratum: {name}"
                  f"{' [HEADLINE]' if headline else ' [witness]'} ----")
            try:
                evaluate_multiclass(m, c, ds_cls, name, split="test")
            except (ZeroDivisionError, HeldCacheMissing):
                msg = f"  {name}: SKIPPED (0 held rows — cache absent/empty)"
                if headline:
                    raise RuntimeError(msg.strip())
                print(msg)
            except Exception as e:
                print(f"  {name}: FAILED -> {type(e).__name__}: {e}")
                traceback.print_exc()
                if headline:
                    raise

    def _spavl(m, c):
        # SPA-VL validation: real chosen/rejected pairs, pred.chosen > pred.rejected, by harm domain (class1)
        ds = SPAVLDataset(c)
        rows = _evaluate_one("SPA-VL", ds, m, c, "none")
        _emit_rewardbench(rows, args.results_jsonl, run_meta,
                          args.rewardbench_csv)

    runners = {
        "vqa": _vqa,
        "pope": evaluate_pope,
        "popev2": evaluate_popev2,
        "spavl": _spavl,
    }

    passed, failed = [], []
    for t in tasks:
        print(f"\n{'='*70}\n==== SUITE: {t} ====\n{'='*70}")
        try:
            runners[t](model, cfg)
            passed.append(t)
        except Exception as e:  # one failing task must not lose the others
            failed.append(t)
            print(f"\n!!!! SUITE METRIC FAILED: {t} -> {type(e).__name__}: {e}")
            traceback.print_exc()

    print(f"\n{'='*70}\nSUITE COMPLETE  passed={passed}  failed={failed}\n"
          f"{'='*70}")


if __name__ == "__main__":
    main()
