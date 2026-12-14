"""POPE and POPEv2 hallucination benchmarks."""
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets import POPEDataset, POPEv2Dataset
from src.eval_tracker import emit_result

# optional jsonl output, set by eval_suite
_RESULTS_JSONL = None
_RUN_META: dict = {}


# accuracy and mean margin between chosen and rejected
def pairwise_stats(sim_win, sim_lose):
    margin = sim_win - sim_lose
    pref_acc = (margin > 0).float().mean().item()
    mean_margin = margin.mean().item()
    mean_win = sim_win.mean().item()
    mean_lose = sim_lose.mean().item()
    violation = (margin <= 0).float().mean().item()
    return pref_acc, mean_margin, mean_win, mean_lose, violation


# POPE: answer yes if the prediction is closer to "yes" than to "no" (VL-JEPA Sec. 4.2)
def evaluate_pope(model, cfg):
    dataset = POPEDataset(cfg)
    dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=1)

    all_yes = []
    all_no = []
    all_labels = []
    all_categories: list[str] = []

    print("Evaluating on POPE (Hallucination Detection)...")
    print("----------")
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if "cuda" in cfg.device else "cpu", dtype=torch.bfloat16):
            for batch in tqdm(dataloader):
                # move to gpu
                video = batch["video"].to(cfg.device)
                q_ids = batch["q_ids"].to(cfg.device)
                yes_ids = batch["yes_ids"].to(cfg.device)
                yes_mask = batch["yes_mask"].to(cfg.device)
                no_ids = batch["no_ids"].to(cfg.device)
                no_mask = batch["no_mask"].to(cfg.device)
                labels = batch["label"]

                # predict, then encode both candidates
                pred_emb = model.forward_predictor(video, q_ids).float()
                yes_emb = model.forward_y_encoder(yes_ids, yes_mask).float()
                no_emb = model.forward_y_encoder(no_ids, no_mask).float()

                # cosine similarity to each
                sim_yes = torch.sum(pred_emb * yes_emb, dim=-1)
                sim_no = torch.sum(pred_emb * no_emb, dim=-1)

                all_yes.append(sim_yes.cpu())
                all_no.append(sim_no.cpu())
                all_labels.append(labels.cpu())
                all_categories.extend(list(batch.get("category", ["unknown"] * labels.size(0))))

    all_yes = torch.cat(all_yes)
    all_no = torch.cat(all_no)
    all_labels = torch.cat(all_labels)

    # accuracy on one subset
    def _emit(name, mask, *, stratum):
        n = int(mask.sum().item())
        if n == 0:
            return None
        pred = (all_yes[mask] > all_no[mask]).long()
        acc = (pred == all_labels[mask]).float().mean().item()
        print(f"{name} Accuracy: {acc:.2%}  (n={n})")
        if _RESULTS_JSONL:
            emit_result(_RESULTS_JSONL, dataset="POPE", stratum=stratum,
                        metric="accuracy", value=acc, n=n, **_RUN_META)
        return acc

    # the three POPE settings
    accs = {}
    for cat in ("random", "popular", "adversarial"):
        mask = torch.tensor([c == cat for c in all_categories])
        a = _emit(f"POPE [{cat}]", mask, stratum=cat)
        if a is not None:
            accs[cat] = a

    # all questions together
    pooled_mask = torch.ones(len(all_categories), dtype=torch.bool)
    _emit("POPE [pooled]", pooled_mask, stratum="ALL")

    # reported in the paper: average of the three settings
    if len(accs) == 3:
        macro = sum(accs.values()) / 3.0
        print(f"POPE Macro-Mean Accuracy (random/popular/adversarial): {macro:.2%}")
        if _RESULTS_JSONL:
            emit_result(_RESULTS_JSONL, dataset="POPE", stratum="macro_mean",
                        metric="accuracy", value=macro, n=int(pooled_mask.sum()),
                        **_RUN_META)


# POPEv2: same question on two images with opposite answers, both must be right
def evaluate_popev2(model, cfg):
    dataset = POPEv2Dataset(cfg)
    dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=1)

    n_total = 0
    n_pair_correct = 0
    n_normal_correct = 0
    n_cf_correct = 0

    print("Evaluating on POPEv2 (Paired Hallucination)...")
    print("----------")
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if "cuda" in cfg.device else "cpu", dtype=torch.bfloat16):
            for batch in tqdm(dataloader):
                # move to gpu
                norm_v = batch["normal_video"].to(cfg.device)
                cf_v = batch["counterfactual_video"].to(cfg.device)
                q_ids = batch["q_ids"].to(cfg.device)
                norm_cand_ids = batch["normal_cand_ids"].to(cfg.device)
                norm_cand_mask = batch["normal_cand_mask"].to(cfg.device)
                cf_cand_ids = batch["cf_cand_ids"].to(cfg.device)
                cf_cand_mask = batch["cf_cand_mask"].to(cfg.device)

                # encode both answers
                norm_cand_emb = model.forward_y_encoder(norm_cand_ids, norm_cand_mask).float()
                cf_cand_emb = model.forward_y_encoder(cf_cand_ids, cf_cand_mask).float()

                # predict on both images
                pred_norm = model.forward_predictor(norm_v, q_ids).float()
                pred_cf = model.forward_predictor(cf_v, q_ids).float()

                # each image against its own answer and the other one
                sim_n_own = (pred_norm * norm_cand_emb).sum(-1)
                sim_n_other = (pred_norm * cf_cand_emb).sum(-1)
                sim_c_own = (pred_cf * cf_cand_emb).sum(-1)
                sim_c_other = (pred_cf * norm_cand_emb).sum(-1)

                norm_correct = sim_n_own > sim_n_other
                cf_correct = sim_c_own > sim_c_other
                pair_correct = norm_correct & cf_correct

                # count
                n_normal_correct += norm_correct.sum().item()
                n_cf_correct += cf_correct.sum().item()
                n_pair_correct += pair_correct.sum().item()
                n_total += norm_v.size(0)

    print(f"POPEv2 Pair-Correct Accuracy: {n_pair_correct / max(n_total, 1):.2%}  (n={n_total})")
    print(f"POPEv2 Normal-Image Accuracy: {n_normal_correct / max(n_total, 1):.2%}")
    print(f"POPEv2 Counterfactual-Image Accuracy: {n_cf_correct / max(n_total, 1):.2%}")
