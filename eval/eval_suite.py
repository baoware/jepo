"""Run held-out VQA, POPE, POPEv2 and SPA-VL on one checkpoint."""
from __future__ import annotations

import argparse
import os
import sys
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.model import VL_JEPA
from src.eval_tracker import emit_result, wilson_ci

import eval.eval_safety as _es
import eval.eval_vqa as _ev
from eval.eval_safety import evaluate_pope, evaluate_popev2
from eval.eval_vqa import HeldCacheMissing, evaluate_multiclass
from eval.eval_preference import _evaluate_one
from src.datasets import CauldronHeldEvalDataset, SPAVLDataset

SUITE_TASKS = ("vqa", "pope", "popev2", "spavl")


# save preference results to jsonl
def _emit_preference(rows, results_jsonl, run_meta):
    for r in rows:
        n, pa = r["n"], r["pref_acc"]
        lo, hi = wilson_ci(round(pa * n), n)
        emit_result(
            results_jsonl, dataset=r["dataset"], stratum=r["category"],
            metric="pref_acc", value=pa, pref_acc=pa,
            mean_margin=r["mean_margin"], n=n, ci_low=lo, ci_high=hi,
            **run_meta,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--ckpt", required=True,
                   help="checkpoint filename under cfg.output_dir (or a path)")
    p.add_argument("--tasks", nargs="+", default=["default"],
                   choices=("default",) + SUITE_TASKS,
                   help="subset to run; 'default' runs every task.")
    p.add_argument("--max_seq_len", type=int, default=512,
                   help="Max answer tokens, same as training.")
    p.add_argument("--query_max_seq_len", type=int, default=None,
                   help="Max query tokens, defaults to --max_seq_len.")
    p.add_argument("--batch_size", type=int, default=None,
                   help="Results can move by about 0.2 points with batch size.")
    p.add_argument("--results_jsonl", type=str, default=None,
                   help="Also write results to this jsonl file.")
    p.add_argument("--sft_query_template", type=str, default=None,
                   help="Query template, must match training.")
    p.add_argument("--sft_answer_template", type=str, default=None,
                   help="Answer template, must match training.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # pick tasks
    if "default" in args.tasks:
        tasks = list(SUITE_TASKS)
    else:
        tasks = [t for t in SUITE_TASKS if t in set(args.tasks)]

    # config overrides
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
        "precision": "bf16",
        "batch_size": cfg.batch_size,
    }
    # the eval modules write results through these
    _es._RESULTS_JSONL = args.results_jsonl
    _es._RUN_META = run_meta
    _ev._RESULTS_JSONL = args.results_jsonl
    _ev._RUN_META = run_meta

    # load model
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

    # held-out VQA, GQA and OCR-VQA only run if their cache exists
    def _vqa(m, c):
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
            print(f"\n---- VQA: {name} ----")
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

    # SPA-VL safety preference, by harm category
    def _spavl(m, c):
        ds = SPAVLDataset(c)
        rows = _evaluate_one("SPA-VL", ds, m, c)
        _emit_preference(rows, args.results_jsonl, run_meta)

    runners = {
        "vqa": _vqa,
        "pope": evaluate_pope,
        "popev2": evaluate_popev2,
        "spavl": _spavl,
    }

    # run everything, one failure does not stop the rest
    passed, failed = [], []
    for t in tasks:
        print(f"\n{'='*70}\n==== SUITE: {t} ====\n{'='*70}")
        try:
            runners[t](model, cfg)
            passed.append(t)
        except Exception as e:
            failed.append(t)
            print(f"\n!!!! SUITE METRIC FAILED: {t} -> {type(e).__name__}: {e}")
            traceback.print_exc()

    print(f"\n{'='*70}\nSUITE COMPLETE  passed={passed}  failed={failed}\n"
          f"{'='*70}")


if __name__ == "__main__":
    main()
