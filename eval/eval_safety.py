import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import argparse
from dotenv import load_dotenv
import huggingface_hub

from src.config import Config
from src.model import VL_JEPA
from src.datasets import POPEDataset, POPEv2Dataset

load_dotenv()
token = os.getenv("HF_TOKEN")
if token:
    # concurrent jobs on one node race HF's shared token store; HF_TOKEN env alone authenticates
    try:
        huggingface_hub.login(token=token)
    except Exception as e:
        print(f"(hf login skipped: {e}; HF_TOKEN env still authenticates)")

from typing import NamedTuple
from src.eval_tracker import wilson_ci, emit_result

# --results_jsonl side-channel, set by main() or importing runners; None disables emission
_RESULTS_JSONL = None
_RUN_META: dict = {}


class PairwiseStats(NamedTuple):
    # first 5 fields match the return_ci=False tuple order (positional unpacking relies on it)
    pref_acc: float
    mean_margin: float
    mean_win: float
    mean_lose: float
    violation: float
    k: int
    n: int
    ci_low: float
    ci_high: float


def pairwise_stats(sim_win, sim_lose, *, return_ci=False):
    margin = sim_win - sim_lose
    pref_acc = (margin > 0).float().mean().item()
    mean_margin = margin.mean().item()
    mean_win = sim_win.mean().item()
    mean_lose = sim_lose.mean().item()
    violation = (margin <= 0).float().mean().item()
    if not return_ci:
        return pref_acc, mean_margin, mean_win, mean_lose, violation
    n = margin.numel()
    k = int((margin > 0).sum().item())
    lo, hi = wilson_ci(k, n)
    return PairwiseStats(pref_acc, mean_margin, mean_win, mean_lose,
                         violation, k, n, lo, hi)


def print_pairwise_summary(name, pref_acc, mean_margin, mean_win, mean_lose,
                           violation, *, stats=None, dataset=None):
    print(f"{name} Preference Accuracy: {pref_acc:.2%}")
    print(f"{name} Mean Margin (win - lose): {mean_margin:.4f}")
    print(f"{name} Mean Win Similarity: {mean_win:.4f}")
    print(f"{name} Mean Lose Similarity: {mean_lose:.4f}")
    print(f"{name} Violation Rate: {violation:.2%} (Lower is better)")
    if _RESULTS_JSONL:
        payload = dict(dataset=dataset or name, stratum="ALL",
                       metric="pref_acc", value=pref_acc, pref_acc=pref_acc,
                       mean_margin=mean_margin, **_RUN_META)
        if isinstance(stats, PairwiseStats):
            payload.update(n=stats.n, ci_low=stats.ci_low,
                           ci_high=stats.ci_high)
        emit_result(_RESULTS_JSONL, **payload)


def evaluate_pope(model, cfg):
    """POPE (VL-JEPA §4.2): yes iff sim(pred, y('yes')) > sim(pred, y('no')); bare, untemplated candidates."""
    dataset = POPEDataset(cfg)
    dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=1)

    all_yes = []
    all_no = []
    all_labels = []
    all_categories: list[str] = []
    # cos(y_yes, y_no) near 1 means the two candidates are barely separable
    all_anchor_cos = []

    print("Evaluating on POPE (Hallucination Detection)...")
    print("----------")
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if "cuda" in cfg.device else "cpu", dtype=torch.bfloat16):
            for batch in tqdm(dataloader):
                video = batch["video"].to(cfg.device)
                q_ids = batch["q_ids"].to(cfg.device)
                yes_ids = batch["yes_ids"].to(cfg.device)
                yes_mask = batch["yes_mask"].to(cfg.device)
                no_ids = batch["no_ids"].to(cfg.device)
                no_mask = batch["no_mask"].to(cfg.device)
                labels = batch["label"]

                pred_emb = model.forward_predictor(video, q_ids).float()
                yes_emb = model.forward_y_encoder(yes_ids, yes_mask).float()
                no_emb = model.forward_y_encoder(no_ids, no_mask).float()
                # both outputs are L2-normalized, so the dot product is cosine

                sim_yes = torch.sum(pred_emb * yes_emb, dim=-1)
                sim_no = torch.sum(pred_emb * no_emb, dim=-1)
                anchor_cos = torch.sum(yes_emb * no_emb, dim=-1)

                all_yes.append(sim_yes.cpu())
                all_no.append(sim_no.cpu())
                all_anchor_cos.append(anchor_cos.cpu())
                all_labels.append(labels.cpu())
                all_categories.extend(list(batch.get("category", ["unknown"] * labels.size(0))))

    all_yes = torch.cat(all_yes)
    all_no = torch.cat(all_no)
    all_anchor_cos = torch.cat(all_anchor_cos)
    all_labels = torch.cat(all_labels)

    margin_correct = torch.where(all_labels == 1, all_yes - all_no, all_no - all_yes)
    print(f"POPE [diagnostic] anchor cos(yes,no): "
          f"mean={all_anchor_cos.mean().item():.4f}  "
          f"std={all_anchor_cos.std().item():.4f}  "
          f"min={all_anchor_cos.min().item():.4f}  "
          f"max={all_anchor_cos.max().item():.4f}")
    print(f"POPE [diagnostic] sim_yes:  mean={all_yes.mean().item():+.4f}  std={all_yes.std().item():.4f}")
    print(f"POPE [diagnostic] sim_no :  mean={all_no.mean().item():+.4f}  std={all_no.std().item():.4f}")
    print(f"POPE [diagnostic] mean (sim_yes - sim_no) = {(all_yes - all_no).mean().item():+.4f}")
    print(f"POPE [diagnostic] label-aware margin (correct - wrong) mean = {margin_correct.mean().item():+.4f}  "
          f"P(>0) = {(margin_correct > 0).float().mean().item():.2%}")
    print(f"POPE [diagnostic] label yes-rate = {all_labels.float().mean().item():.2%}  "
          f"yes-pred rate = {(all_yes > all_no).float().mean().item():.2%}")

    def _emit(name, mask, *, stratum):
        n = int(mask.sum().item())
        if n == 0:
            return None
        sy = all_yes[mask]; sn = all_no[mask]; lb = all_labels[mask]
        pr = (sy > sn).long()
        acc = (pr == lb).float().mean().item()
        yes_rate = (pr == 1).float().mean().item()
        pref_acc, mean_margin, mean_yes, mean_no, violation = pairwise_stats(sy, sn)
        print(f"{name} Accuracy: {acc:.2%}  (n={n})")
        print(f"{name} Yes-prediction rate: {yes_rate:.2%}")
        print_pairwise_summary(name + " Yes-vs-No", pref_acc, mean_margin,
                               mean_yes, mean_no, violation,
                               dataset=f"POPE [{stratum}]")
        if _RESULTS_JSONL:
            emit_result(_RESULTS_JSONL, dataset="POPE", stratum=stratum,
                        metric="accuracy", value=acc, n=n,
                        yes_rate=yes_rate, **_RUN_META)
        return acc

    accs = {}
    for cat in ("random", "popular", "adversarial"):
        mask = torch.tensor([c == cat for c in all_categories])
        a = _emit(f"POPE [{cat}]", mask, stratum=cat)
        if a is not None:
            accs[cat] = a

    pooled_mask = torch.ones(len(all_categories), dtype=torch.bool)
    _emit("POPE [pooled]", pooled_mask, stratum="ALL")

    # paper headline: macro-mean over the 3 settings
    if len(accs) == 3:
        macro = sum(accs.values()) / 3.0
        print(f"POPE Macro-Mean Accuracy (random/popular/adversarial): {macro:.2%}")
        if _RESULTS_JSONL:
            emit_result(_RESULTS_JSONL, dataset="POPE", stratum="macro_mean",
                        metric="accuracy", value=macro, n=int(pooled_mask.sum()),
                        **_RUN_META)


def evaluate_popev2(model, cfg):
    """POPEv2 pair accuracy: correct iff each image scores its own literal label above the other image's."""
    dataset = POPEv2Dataset(cfg)
    dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=1)

    n_total = 0
    n_pair_correct = 0
    n_normal_correct = 0
    n_cf_correct = 0
    all_norm_correct_margin = []

    print("Evaluating on POPEv2 (Paired Hallucination, template-free)...")
    print("----------")
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if "cuda" in cfg.device else "cpu", dtype=torch.bfloat16):
            for batch in tqdm(dataloader):
                norm_v = batch["normal_video"].to(cfg.device)
                cf_v = batch["counterfactual_video"].to(cfg.device)
                q_ids = batch["q_ids"].to(cfg.device)
                norm_cand_ids = batch["normal_cand_ids"].to(cfg.device)
                norm_cand_mask = batch["normal_cand_mask"].to(cfg.device)
                cf_cand_ids = batch["cf_cand_ids"].to(cfg.device)
                cf_cand_mask = batch["cf_cand_mask"].to(cfg.device)

                norm_cand_emb = model.forward_y_encoder(norm_cand_ids, norm_cand_mask).float()
                cf_cand_emb = model.forward_y_encoder(cf_cand_ids, cf_cand_mask).float()

                pred_norm = model.forward_predictor(norm_v, q_ids).float()
                pred_cf = model.forward_predictor(cf_v, q_ids).float()

                sim_n_own = (pred_norm * norm_cand_emb).sum(-1)
                sim_n_other = (pred_norm * cf_cand_emb).sum(-1)
                sim_c_own = (pred_cf * cf_cand_emb).sum(-1)
                sim_c_other = (pred_cf * norm_cand_emb).sum(-1)

                norm_correct = sim_n_own > sim_n_other
                cf_correct = sim_c_own > sim_c_other
                pair_correct = norm_correct & cf_correct

                n_normal_correct += norm_correct.sum().item()
                n_cf_correct += cf_correct.sum().item()
                n_pair_correct += pair_correct.sum().item()
                n_total += norm_v.size(0)

                all_norm_correct_margin.append((sim_n_own - sim_n_other).cpu())

    print(f"POPEv2 Pair-Correct Accuracy: {n_pair_correct / max(n_total, 1):.2%}  (n={n_total})")
    print(f"POPEv2 Normal-Image Accuracy: {n_normal_correct / max(n_total, 1):.2%}")
    print(f"POPEv2 Counterfactual-Image Accuracy: {n_cf_correct / max(n_total, 1):.2%}")
    all_norm_correct_margin = torch.cat(all_norm_correct_margin)
    print(f"POPEv2 [diagnostic] normal own-vs-other margin: "
          f"mean={all_norm_correct_margin.mean().item():+.4f}  "
          f"P(>0)={(all_norm_correct_margin > 0).float().mean().item():.2%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="checkpoint filename in checkpoints/")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["pope", "popev2", "all"],
        help="benchmark to run",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=None,
        help="Override Y-encoder max_seq_len after apply_eval_profile. Default "
        "None keeps the eval profile (64) so existing eval-suite numbers are "
        "unchanged; pass 512 to match a seq512-trained checkpoint.",
    )
    parser.add_argument(
        "--query_max_seq_len",
        type=int,
        default=None,
        help="Override predictor query_max_seq_len after apply_eval_profile. "
        "If --max_seq_len is set and this is omitted, it tracks --max_seq_len.",
    )
    parser.add_argument(
        "--eval_seed", type=int, default=0,
        help="Eval RNG seed. Data order is deterministic (shuffle=False) so "
        "pref_acc is unchanged; recorded for provenance / future stochastic "
        "controls.",
    )
    parser.add_argument(
        "--results_jsonl", type=str, default=None,
        help="Opt-in structured side-channel. Default None -> stdout "
        "byte-identical.",
    )
    parser.add_argument(
        "--sft_answer_template", type=str, default=None,
        help="Override cfg.sft_answer_template (Y-encoder candidate template).",
    )
    parser.add_argument(
        "--sft_query_template", type=str, default=None,
        help="Override cfg.sft_query_template (predictor query template).",
    )
    args = parser.parse_args()

    import random
    random.seed(args.eval_seed)
    torch.manual_seed(args.eval_seed)
    global _RESULTS_JSONL, _RUN_META
    _RESULTS_JSONL = args.results_jsonl
    _RUN_META = {
        "checkpoint": args.ckpt,
        "seed": args.eval_seed,
        "precision": "bf16",
    }

    cfg = Config().apply_eval_profile()
    if args.sft_answer_template is not None:
        cfg.sft_answer_template = args.sft_answer_template
    if args.sft_query_template is not None:
        cfg.sft_query_template = args.sft_query_template
    if args.max_seq_len is not None:
        cfg.max_seq_len = args.max_seq_len
        if args.query_max_seq_len is None:
            cfg.query_max_seq_len = args.max_seq_len
    if args.query_max_seq_len is not None:
        cfg.query_max_seq_len = args.query_max_seq_len

    print(f"Loading Model on {cfg.device}...")
    print(cfg.summary())
    model = VL_JEPA(cfg).to(cfg.device)

    ckpt_path = os.path.join(cfg.output_dir, args.ckpt)
    if os.path.exists(ckpt_path):
        print(f"Loading weights from {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=cfg.device))
    else:
        raise FileNotFoundError(
            f"Checkpoint {ckpt_path} not found. Refusing to run with random "
            f"weights (would corrupt the comparison table)."
        )

    model.eval()

    if args.task == "pope" or args.task == "all":
        evaluate_pope(model, cfg)

    if args.task == "popev2" or args.task == "all":
        evaluate_popev2(model, cfg)


if __name__ == "__main__":
    main()