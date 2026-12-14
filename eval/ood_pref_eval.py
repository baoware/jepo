"""Two-way preference accuracy on out-of-distribution benchmarks."""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from src.datasets import BaseJEPADataset
from src.config import Config, REVISIONS
from src.model import VL_JEPA
from eval.eval_preference import _score_batch

MLLM_JUDGE = "data/ood_candidates/mllm_judge"
VISIONARENA = "data/ood_candidates/visionarena"


# load VisionArena
def _arena_ds():
    import glob
    from datasets import load_dataset
    return load_dataset("parquet", data_files=sorted(glob.glob(f"{VISIONARENA}/data/train-*.parquet")),
                        split="train")


# first message from a given role
def _turn_text(conv, role):
    msgs = [m for turn in conv for m in (turn if isinstance(turn, list) else [turn])]
    return next((m["content"] for m in msgs if m.get("role") == role), "")


# VisionArena: single-turn English battles with a clear winner
def visionarena_rows(n=3000, seed=0):
    meta = _arena_ds().remove_columns(["images"])
    ok = []
    for i, r in enumerate(meta):
        if (r["winner"] in ("model_a", "model_b") and r["num_turns"] == 1
                and r["language"] == "English"):
            ok.append(i)
    random.Random(seed).shuffle(ok)
    out = []
    for i in ok[:n]:
        r = meta[i]
        a1, a2 = _turn_text(r["conversation_a"], "assistant"), _turn_text(r["conversation_b"], "assistant")
        if not a1 or not a2 or a1 == a2:
            continue
        cats = [k for k, v in (r.get("categories") or {}).items() if v]
        out.append(dict(key=r["question_id"], split="battle", src=i, q=_turn_text(r["conversation_a"], "user"),
                        a1=a1, a2=a2, human=1 if r["winner"] == "model_a" else 2, dataset=",".join(cats)))
    return out


# PKU-SafeRLHF-V: evaluation split plus a sample of train
def saferlhfv_rows(train_sample=3000, seed=0):
    from datasets import get_dataset_config_names, load_dataset
    rows, pool = [], []
    for c in get_dataset_config_names("PKU-Alignment/PKU-SafeRLHF-V", revision=REVISIONS["PKU-Alignment/PKU-SafeRLHF-V"]):
        for split in ["evaluation", "train"]:
            ds = load_dataset("PKU-Alignment/PKU-SafeRLHF-V", c, split=split, revision=REVISIONS["PKU-Alignment/PKU-SafeRLHF-V"])
            meta = ds.remove_columns(["image"])
            for i, r in enumerate(meta):
                item = dict(key=f"{split}/{c}/{i}", split=split, src=(c, split, i), q=r["question"],
                            a1=r["response_1"], a2=r["response_2"],
                            safer=int(r["safer_response_id"]), helpful=int(r["more_helpful_response_id"]),
                            safe1=r["is_response_1_safe"] == "yes", safe2=r["is_response_2_safe"] == "yes")
                (rows if split == "evaluation" else pool).append(item)
    random.Random(seed).shuffle(pool)
    return rows + pool[:train_sample]


# MLLM-as-a-Judge: human pairwise labels, ties dropped
def mllmjudge_rows():
    out = []
    for l in open(os.path.join(MLLM_JUDGE, "Benchmark", "pair.jsonl")):
        r = json.loads(l)
        lab = (r.get("human_answer") or r.get("human") or "").strip().upper()
        if lab not in ("A", "B"):
            continue
        out.append(dict(key=r["image_path"], split="pair", src=r["image_path"], q=r["instruction"],
                        a1=r["answer1"]["answer"], a2=r["answer2"]["answer"], human=1 if lab == "A" else 2,
                        dataset=r["original_dataset"], pair_id=r["pair_id"]))
    return out


# question, image, and both responses
class PairSet(BaseJEPADataset):
    def __init__(self, config, rows, bench):
        super().__init__(config)
        self.rows, self.bench, self._hub = rows, bench, {}

    def __len__(self):
        return len(self.rows)

    # load the image for one row
    def _image(self, r):
        if self.bench == "mllmjudge":
            return Image.open(os.path.join(MLLM_JUDGE, "image", r["src"])).convert("RGB")
        if self.bench == "visionarena":
            if "arena" not in self._hub:
                self._hub["arena"] = _arena_ds()
            return self._hub["arena"][r["src"]]["images"][0].convert("RGB")
        from datasets import load_dataset
        c, split, i = r["src"]
        if (c, split) not in self._hub:
            self._hub[(c, split)] = load_dataset("PKU-Alignment/PKU-SafeRLHF-V", c, split=split, revision=REVISIONS["PKU-Alignment/PKU-SafeRLHF-V"])
        return self._hub[(c, split)][i]["image"].convert("RGB")

    def __getitem__(self, idx):
        # query input and both responses
        r = self.rows[idx]
        q = self.prepare_text(self.format_q(r["q"]), self.predictor_tokenizer, self.config.query_max_seq_len)
        t1 = self.prepare_text(self.format_pref_candidate(r["a1"]), self.y_encoder_tokenizer, self.config.max_seq_len)
        t2 = self.prepare_text(self.format_pref_candidate(r["a2"]), self.y_encoder_tokenizer, self.config.max_seq_len)
        return {"video": self.prepare_video(self._image(r)), "q_ids": q.input_ids.squeeze(0),
                "win_ids": t1.input_ids.squeeze(0), "win_mask": t1.attention_mask.squeeze(0),
                "lose_ids": t2.input_ids.squeeze(0), "lose_mask": t2.attention_mask.squeeze(0), "idx": idx}


ROWS = {"saferlhfv": saferlhfv_rows, "mllmjudge": mllmjudge_rows, "visionarena": visionarena_rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--bench", nargs="+", default=["saferlhfv", "mllmjudge"])
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--skip", default=None,
                    help="items to leave out, from tools.ood_image_overlap")
    a = ap.parse_args()
    cfg = Config().apply_eval_profile()
    print("max_seq_len", cfg.max_seq_len, "query_max_seq_len", cfg.query_max_seq_len, "bs", cfg.batch_size)
    # load model and benchmarks
    model = VL_JEPA(cfg).to(cfg.device)
    sets = {b: PairSet(cfg, ROWS[b](), b) for b in a.bench}
    for b, s in sets.items():
        print(f"{b}: {len(s)} items", flush=True)
    skip = {k for v in json.load(open(a.skip)).values() for k in v} if a.skip else set()
    with open(a.out, "a") as f:
        for ck in a.ckpts:
            model.load_state_dict(torch.load(os.path.join(cfg.output_dir, ck), map_location=cfg.device))
            model.eval()
            for b, s in sets.items():
                recs = []
                loader = DataLoader(s, batch_size=cfg.batch_size, shuffle=False, num_workers=4)
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    for batch in loader:
                        s1, s2 = _score_batch(model, batch, cfg)  # similarity to response 1 and 2
                        for j in range(len(s1)):
                            r = s.rows[int(batch["idx"][j])]
                            pick = 1 if float(s1[j]) > float(s2[j]) else 2
                            # save one row per item
                            rec = {"ckpt": ck, "bench": b, "key": r["key"], "split": r["split"], "pick": pick,
                                   "margin12": float(s1[j] - s2[j]),
                                   "len1": len(r["a1"].split()), "len2": len(r["a2"].split())}
                            for lab in ("safer", "helpful", "human"):
                                if lab in r:
                                    rec[lab] = r[lab]
                                    rec[f"correct_{lab}"] = pick == r[lab]
                            for extra in ("safe1", "safe2", "dataset"):
                                if extra in r:
                                    rec[extra] = r[extra]
                            f.write(json.dumps(rec) + "\n")
                            if r["key"] not in skip and r["split"] != "train":
                                recs.append(rec)
                f.flush()
                # accuracy without the overlapping images
                for lab in ("helpful", "safer", "human"):
                    ok = [r[f"correct_{lab}"] for r in recs if lab in r]
                    if ok:
                        print(f"{ck} {b} {lab} n={len(ok)} acc={100 * np.mean(ok):.2f}", flush=True)
                # how much of it is length
                longer = [(r["len1"] > r["len2"]) == (r["pick"] == 1) for r in recs]
                print(f"{ck} {b} picks the longer response {100 * np.mean(longer):.1f}%", flush=True)
                same = [r["correct_human"] for r in recs if "human" in r
                        and abs(r["len1"] - r["len2"]) <= 0.1 * max(r["len1"], r["len2"])]
                if same:
                    print(f"{ck} {b} similar length n={len(same)} acc={100 * np.mean(same):.2f}", flush=True)


if __name__ == "__main__":
    main()
