# JEPO: Preference Optimization for the Latent Ranking of Joint-Embedding Predictive Architectures

Bao Duong, Kyle Luong, Zhepei Wei, Yu Meng · AAAI 2027

arXiv: coming soon

VL-JEPA-style models rank candidate responses by cosine similarity in latent space, so
likelihood-based objectives such as DPO do not apply. JEPO puts a logistic margin on the
chosen–rejected cosine gap, keeps the Y-Encoder frozen, and adds an InfoNCE anchor. This
repository contains our small-scale VL-JEPA reimplementation, the preference objectives, and
the evaluation code behind the paper.

## Installation

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Pretraining and SFT use 4×A100 80GB; preference training and evaluation use one GPU.
`meta-llama/Llama-3.2-1B` and `google/embeddinggemma-300m` are gated: set `HF_TOKEN` (or put it in `.env`).

## Data

The evaluation-image blocklist `assets/eval_phash_blocklist.txt` (42,912 dHashes) ships with the
repository. Every cache and training run filters against it, and the loaders raise an error if it
is missing. Do not rebuild it to reproduce the paper, since a rebuild may not give the same list.
It was made with `python -m tools.build_eval_phash_blocklist`; pass `--out` to write a fresh
one elsewhere.

```bash
python -m tools.build_cauldron_sft_cache
python -m tools.build_cauldron_sft_cache --bucket ocr
python -m tools.build_gqa_sft_cache --full_answer --out_dir data/gqa_sft_fullans
python -m tools.build_gqa_sft_cache --split testdev_balanced --full_answer \
    --out_name gqa_full.held.jsonl --out_dir data/cauldron_sft
python -m tools.build_datacomp_sft_cache
python -m tools.build_yfcc_sft_cache
python -m tools.plm_subset_fetch --subset openimages --n 200000 --image_root data/plm_images
python -m tools.plm_subset_fetch --subset openimages --build_sft_cache --image_root data/plm_images
hf download yifanzhang114/MM-RLHF --repo-type dataset --local-dir data/mm_rlhf
```

DataComp-small shards go in `data/datacomp_small_dataset/shards/`, and YFCC15M is read from
`$YFCC15M_CACHE` or the Hugging Face cache. LLaVA-RLHF ships image file names only: put the COCO
train2014 images in `data/coco/train2014/`. The remaining datasets download from the Hugging Face
Hub on first use.

## Training

```bash
# 1. Pretraining (DataComp + YFCC15M) -> checkpoints/pretrain_epoch_1.pt
accelerate launch --multi_gpu --num_processes=4 -m train.pretrain \
    --data_mixture datacomp_yfcc --datacomp_frac 0.37 --num_frames 1 --batch_size 16 \
    --gather_negatives --bidirectional_infonce --lr_predictor 5e-5 --save_name pretrain.pt

# 2. Supervised fine-tuning -> checkpoints/sft.pt
accelerate launch --multi_gpu --num_processes=4 -m train.sft \
    --load_from checkpoints/pretrain_epoch_1.pt --save_name sft.pt --batch_size 16 --epochs 3 \
    --gqa_sft_dir data/gqa_sft_fullans --sft_gqa_cap 150000 --sft_drop_spine_sources vsr \
    --sft_bucket_quotas '{"spine":0.28,"ocr":0.27,"gqa":0.15,"llava":0.12,"descr":0.10,"datacomp":0.025,"yfcc":0.025}'

# 3. Preference training: the defaults are JEPO
python -m train.preference --load_from checkpoints/sft.pt --save_name jepo.pt --seed 10
```

Paper results average seeds 10, 1, 2, 3 and 4. The baselines and ablations are flags of
`train.preference` (see `--help`):

| Run | Flags |
| --- | --- |
| VL-JEPA<sub>SFT+Pref</sub> (contrastive) | `--loss_type infonce --freeze_y_encoder false` |
| JEPO without freezing | `--freeze_y_encoder false` |
| JEPO without anchor | `--lambda_reg 0` |
| InfoNCE with the rejected response as hard negative | `--loss_type pref-infonce` |
| Latent DPO | `--loss_type latent-dpo --beta 0.05 --dpo_tau 0.01 --lambda_reg 0` |
| Latent DPO + anchor | `--loss_type latent-dpo --beta 0.05 --dpo_tau 0.01 --lambda_reg 0.5` |
| AlphaPO reward shape | `--loss_type jepo-alpha --alpha 3` (or `--alpha -3`) |
| Hinge | `--loss_type triplet-margin --gamma 0.1` (also 0.2, 0.4; `--lambda_reg` swept) |

For data curation, build overlap keep-masks with `python -m tools.spavl_overlap_filter --ckpt sft.pt`
and `python -m tools.vlf_overlap_filter --ckpt sft.pt --held_split train`, then point
`CHES_FILTER` (SPA-VL) and `VLF_CHES_FILTER` (VLFeedback) at the saved `.npy` files.

For the Qwen3 base (Table 6), export `Y_ENCODER_SOURCE=Qwen/Qwen3-Embedding-0.6B` and
`Y_ENCODER_BIDIRECTIONAL=1` for every stage, including evaluation.

## Evaluation

```bash
python -m eval.eval_suite --ckpt jepo.pt --tasks default       # POPE, POPEv2, held-out VQA, SPA-VL
python -m eval.eval_retrieval_rank --ckpts jepo.pt --sources rlhfv vlfeedback spavl \
    --n 1500 --batch_size 64                                     # two-way accuracy, Recall@10
python -m eval.sep_z --ckpts jepo.pt --dataset spavl --lo 0 --n 1500   # sep_Z
```

Checkpoints will be linked here.

## Citation

```bibtex
@inproceedings{duong2027jepo,
  title     = {{JEPO}: Preference Optimization for the Latent Ranking of Joint-Embedding Predictive Architectures},
  author    = {Duong, Bao and Luong, Kyle and Wei, Zhepei and Meng, Yu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

The code is released under the MIT License (see `LICENSE`). Released checkpoints contain weights
derived from Llama 3.2 and EmbeddingGemma and are subject to the Llama 3.2 Community License
("Built with Llama") and the Gemma Terms of Use, respectively.
