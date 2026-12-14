"""Linear probe for object presence, reads the predicted embedding only (no Y-Encoder)."""
import argparse, hashlib, json, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegressionCV
from src.config import Config
from src.model import VL_JEPA
from src.datasets import POPEDataset

PAIRS_PER_QUESTION = 40


# predicted embedding for every question
def embed(model, ds, cfg, perm=None):
    if perm is not None:
        ds = _Shuffled(ds, perm)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=4)
    out = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for b in loader:
            out.append(model.forward_predictor(b["video"].to(cfg.device), b["q_ids"].to(cfg.device)).float().cpu())
    return torch.nn.functional.normalize(torch.cat(out), dim=-1).numpy()


# control: give each question a random other image
class _Shuffled(torch.utils.data.Dataset):
    def __init__(self, ds, perm):
        self.ds, self.perm = ds, perm

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = dict(self.ds[i])
        item["video"] = self.ds[int(self.perm[i])]["video"]
        return item


# same question on two images, one with the object and one without
def matched_pairs(questions, labels, images, in_half, rng):
    by_q = defaultdict(lambda: ([], []))
    for i in np.flatnonzero(in_half):
        by_q[questions[i]][0 if labels[i] == 1 else 1].append(i)
    pairs = []
    for yes, no in by_q.values():
        cand = [(a, b) for a in yes for b in no if images[a] != images[b]]
        if len(cand) > PAIRS_PER_QUESTION:
            cand = [cand[j] for j in rng.choice(len(cand), PAIRS_PER_QUESTION, replace=False)]
        pairs += cand
    return np.array(pairs)


# features are x_yes - x_no, used in both directions so chance is 50%
def symmetric(X, pairs):
    d = X[pairs[:, 0]] - X[pairs[:, 1]]
    return np.concatenate([d, -d]), np.concatenate([np.ones(len(d)), np.zeros(len(d))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--shuffle", action="store_true")
    args = ap.parse_args()

    cfg = Config().apply_eval_profile()
    cfg.max_seq_len = 512; cfg.query_max_seq_len = 512
    ds = POPEDataset(cfg)
    raw = ds.dataset
    y = np.array([1 if str(a).lower().strip().rstrip(".") == "yes" else 0 for a in raw["answer"]])
    q = [str(s).strip().lower() for s in raw["question"]]
    img = [str(s) for s in raw["image_source"]]
    # split train and test by image
    test = np.array([int(hashlib.md5(k.encode()).hexdigest(), 16) % 2 == 1 for k in img])
    rng = np.random.default_rng(0)
    tr_pairs = matched_pairs(q, y, img, ~test, rng)
    te_pairs = matched_pairs(q, y, img, test, rng)
    perm = np.random.default_rng(1).permutation(len(ds)) if args.shuffle else None
    print(f">>> POPE {len(ds)} items, {len(set(img))} images, matched pairs train {len(tr_pairs)} "
          f"test {len(te_pairs)} over {len(set(q))} questions", flush=True)

    model = VL_JEPA(cfg).to(cfg.device)
    for ckpt in args.ckpts:
        model.load_state_dict(torch.load(os.path.join(cfg.output_dir, ckpt), map_location=cfg.device))
        model.eval()
        # fit the probe on train pairs, score on test pairs
        X = embed(model, ds, cfg, perm)
        Xtr, ytr = symmetric(X, tr_pairs)
        clf = LogisticRegressionCV(Cs=np.logspace(-4, 2, 7), cv=5, fit_intercept=False,
                                   max_iter=3000, n_jobs=4).fit(Xtr, ytr)
        # correct when w . (x_yes - x_no) > 0
        w = clf.coef_[0]
        margin = (X[te_pairs[:, 0]] - X[te_pairs[:, 1]]) @ w
        rec = dict(ckpt=os.path.basename(ckpt).replace(".pt", ""), shuffle=bool(args.shuffle),
                   n_train_pairs=int(len(tr_pairs)), n_test_pairs=int(len(te_pairs)),
                   C=float(clf.C_[0]), pair_acc=float((margin > 0).mean() * 100),
                   train_pair_acc=float((Xtr[: len(tr_pairs)] @ w > 0).mean() * 100))
        with open(args.out_jsonl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{rec['ckpt']:44s} test pair acc {rec['pair_acc']:.2f}  train {rec['train_pair_acc']:.2f}  "
              f"(C={rec['C']:.0e})", flush=True)


if __name__ == "__main__":
    main()
