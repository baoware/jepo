import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
from dotenv import load_dotenv
import huggingface_hub
from transformers import AutoTokenizer

from src.eval_tracker import emit_result


class HeldCacheMissing(RuntimeError):
    """A held eval stratum has no candidates because its cache was never built."""


load_dotenv()
token = os.getenv("HF_TOKEN")
if token:
    # concurrent jobs on one node race HF's shared token store; HF_TOKEN env alone authenticates
    try:
        huggingface_hub.login(token=token)
    except Exception as e:
        print(f"(hf login skipped: {e}; HF_TOKEN env still authenticates)")

# --results_jsonl side-channel, set by importing runners; None disables emission
_RESULTS_JSONL = None
_RUN_META: dict = {}

import re as _re
_ARTICLES = {"a", "an", "the"}
_NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
        "ten": "10"}


def _vqa_norm(s: str) -> str:
    """VQA-style normalization: lowercase, strip punctuation, drop articles, number words 0-10 -> digits."""
    s = str(s).strip().lower()
    s = _re.sub(r"[^\w\s]", " ", s)
    toks = [_NUM.get(t, t) for t in s.split() if t not in _ARTICLES]
    return " ".join(toks)

def evaluate_multiclass(model, cfg, dataset_class, name, split):
    dataset = dataset_class(cfg, split=split)

    dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=4)

    unique_answers = dataset.unique_answers
    
    print(f"Pre-encoding {len(unique_answers)} candidate answers for {name}...")
    print("----------")
    
    c_embeds =[]
    y_tokenizer = AutoTokenizer.from_pretrained(cfg.y_encoder_source)
    
    model.eval()
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if "cuda" in cfg.device else "cpu", dtype=torch.bfloat16):
            _a_tmpl = getattr(cfg, "sft_answer_template",
                              "task: sentence similarity | query: {a}")
            for i in tqdm(range(0, len(unique_answers), cfg.batch_size), desc="Encoding Candidates"):
                batch_texts = [_a_tmpl.format(a=ans) for ans in unique_answers[i:i + cfg.batch_size]]
                tokens = y_tokenizer(batch_texts, return_tensors='pt', padding='max_length', max_length=cfg.max_seq_len, truncation=True)
                
                input_ids = tokens.input_ids.to(cfg.device)
                mask = tokens.attention_mask.to(cfg.device)
                
                emb = model.forward_y_encoder(input_ids, mask).float()
                c_embeds.append(emb)
                
    if not c_embeds:
        raise HeldCacheMissing(
            "no candidates for this stratum: the held eval cache is absent or "
            "empty. Build the caches in Stage 0 of README.md before running "
            "the eval suite.")
    # [C, D]
    candidate_embeddings = torch.cat(c_embeds, dim=0)
    candidate_embeddings = F.normalize(candidate_embeddings, p=2, dim=-1)
    
    print(f"Evaluating on {name}...")
    print("----------")
    
    correct = 0
    correct_norm = 0
    total = 0
    
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if "cuda" in cfg.device else "cpu", dtype=torch.bfloat16):
            for batch in tqdm(dataloader, desc=f"{name} Eval"):
                video = batch['video'].to(cfg.device)
                q_ids = batch['q_ids'].to(cfg.device)
                answers = batch['answer_str']
                
                pred_emb = model.forward_predictor(video, q_ids).float()
                
                # [B, D] @ [C, D].T -> [B, C]
                logits = torch.matmul(pred_emb, candidate_embeddings.T)
                
                preds = torch.argmax(logits, dim=1)
                
                # raw (case-insensitive exact) and VQA-normalized match
                for i, pred_idx in enumerate(preds):
                    predicted_text = str(unique_answers[pred_idx.item()]).strip()
                    gold = str(answers[i]).strip()
                    if predicted_text.lower() == gold.lower():
                        correct += 1
                    if _vqa_norm(predicted_text) == _vqa_norm(gold):
                        correct_norm += 1

                total += video.size(0)

    acc = correct / total
    acc_norm = correct_norm / total
    chance = 1.0 / len(unique_answers) if len(unique_answers) > 0 else 0.0
    print(f"{name} Accuracy: {acc:.2%} (Random Chance: {chance:.2%})")
    print(f"{name} Accuracy (VQA-normalized): {acc_norm:.2%}")
    print("----------")
    if _RESULTS_JSONL:
        from src.eval_tracker import wilson_ci
        lo, hi = wilson_ci(correct, total)
        loN, hiN = wilson_ci(correct_norm, total)
        emit_result(_RESULTS_JSONL, dataset=name, stratum="ALL",
                    metric="accuracy", value=acc, pref_acc=acc, n=total,
                    ci_low=lo, ci_high=hi, chance=chance, **_RUN_META)
        emit_result(_RESULTS_JSONL, dataset=name, stratum="ALL",
                    metric="accuracy_norm", value=acc_norm, pref_acc=acc_norm,
                    n=total, ci_low=loN, ci_high=hiN, chance=chance,
                    **_RUN_META)
