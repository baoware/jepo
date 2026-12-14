# JEPO: Preference Optimization for the Latent Ranking of Joint-Embedding Predictive Architectures

Bao Duong, Kyle Luong, Zhepei Wei, Yu Meng · AAAI 2027

[![arXiv](https://img.shields.io/badge/arXiv-2612.21055-b31b1b)](https://arxiv.org/abs/2612.21055)
[![Hugging Face](https://img.shields.io/badge/🤗-Checkpoints-yellow)](https://huggingface.co/bao-duong/Llama-JEPO)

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

Training images that also appear in an evaluation set are dropped using the image hashes in
`assets/eval_phash_blocklist.txt`. Do not rebuild this list, since a rebuild may not give the same hashes.
It also catches a few near-duplicates that our own runs still had (about 0.04%), so row counts can be
slightly lower than in the paper.
VLFeedback's held-out pairs are split by row, so they can share images with its training pairs.

Preference training and the held-out VQA evaluation need:

```bash
python -m tools.build_cauldron_sft_cache
python -m tools.build_cauldron_sft_cache --bucket ocr --max_per_config 120000
hf download lmms-lab/GQA --repo-type dataset --include "train_balanced_*/*" \
    --include "testdev_balanced_*/*" --revision a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8
python -m tools.build_gqa_sft_cache --split testdev_balanced --full_answer \
    --out_name gqa_full.held.jsonl --out_dir data/cauldron_sft
python -m tools.plm_subset_fetch
python -m tools.plm_subset_fetch --build_sft_cache
hf download yifanzhang114/MM-RLHF --repo-type dataset --local-dir data/mm_rlhf --exclude video.zip \
    --revision 29cfeea5929979d12b42a8f30201e03c188408a6
(cd data/mm_rlhf && for z in long mcq safety short; do unzip -q $z.zip; done)
wget http://images.cocodataset.org/zips/train2014.zip && unzip -q train2014.zip -d data/coco
```

The remaining datasets download from the Hugging Face Hub on first use. Every dataset and model is
pinned to the version we used (`REVISIONS` in `src/config.py`).

SFT also needs:

```bash
python -m tools.build_gqa_sft_cache --full_answer --out_dir data/gqa_sft_fullans
hf download Kaichengalex/YFCC15M --repo-type dataset --include "data/train-0000*" \
    --revision fc79df6bae9cbceac054a5d2598c168dfd8fe39b
python -m tools.build_yfcc_sft_cache
python -m tools.build_datacomp_sft_cache
```

Download [DataComp-small](https://github.com/mlfoundations/datacomp) with its own tool and put the
shards in `data/datacomp_small_dataset/shards/`. Its images come from live web links, so your copy
will not be identical to ours. Pretraining draws from DataComp-small and all of YFCC15M, so run the
YFCC15M download above without `--include`. On 4 GPUs the loader reads about a quarter of the YFCC15M
files, and our checkpoints were trained this way.

## Training

```bash
# 1. Pretraining (DataComp + YFCC15M) -> checkpoints/pretrain_epoch_1.pt
accelerate launch --multi_gpu --num_processes=4 -m train.pretrain \
    --data_mixture datacomp_yfcc --datacomp_frac 0.37 --num_frames 1 --batch_size 16 \
    --gather_negatives --bidirectional_infonce --lr_predictor 5e-5 --save_name pretrain.pt

# 2. Supervised finetuning -> checkpoints/sft.pt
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
and `python -m tools.vlf_overlap_filter --ckpt sft.pt`, then pass the saved `.npy` files to
`train.preference` as `--spavl_keep_mask` and `--vlf_keep_mask`.

For the Qwen3 base (Table 6), export `Y_ENCODER_SOURCE=Qwen/Qwen3-Embedding-0.6B` and
`Y_ENCODER_BIDIRECTIONAL=1` for every stage, including evaluation.

## Checkpoints

The checkpoints are on [Hugging Face](https://huggingface.co/bao-duong/Llama-JEPO). Download the paper's JEPO model with:

```bash
hf download bao-duong/Llama-JEPO jepo.pt --local-dir checkpoints
```

| File | Model |
| --- | --- |
| `sft.pt` | Supervised finetuning, the starting point for preference training |
| `jepo.pt` | JEPO at the paper's setting (β=5, γ=1, λ=0.5) |
| `jepo_beta5_gamma4_lambda0.5.pt` | Larger margin, best grounding |
| `jepo_beta5_gamma1_lambda0.2.pt` | Weaker anchor, stronger preference ordering |

## Evaluation

```bash
python -m eval.eval_suite --ckpt jepo.pt --tasks default       # POPE, POPEv2, held-out VQA, SPA-VL
python -m eval.eval_retrieval_rank --ckpts jepo.pt --sources rlhfv vlfeedback spavl \
    --n 1500 --batch_size 64                                     # two-way accuracy, Recall@10
python -m eval.sep_z --ckpts jepo.pt --dataset spavl --lo 0 --n 1500   # sep_Z
```

Held-out VQA needs the caches from the Data section. The other evaluations download what they need.

| Paper | Command |
| --- | --- |
| Tables 1, 3, 5, 6 | `eval.eval_suite` and `eval.eval_retrieval_rank` |
| Table 2, length strata | `python -m eval.spavl_length_stratified --ckpts jepo.pt --lo 0 --n 1500` |
| Table 4, Recall@10 | `eval.eval_retrieval_rank` |
| Table 7, gradient entanglement | `ENT_CKPT=sft.pt ENT_SOURCE=spavl python -m paper.measure_entanglement` |
| Figure 1, example margins | `python -m paper.teaser_margins --ckpts sft.pt jepo.pt` |
| Figures 2 to 4 | `eval.sep_z` and `eval.eval_suite` on each checkpoint |
| Appendix, paired tests | `python -m paper.paired_significance` on the output of `eval.sep_z --per_example_jsonl` |
| Appendix, out-of-distribution pairs | `python -m eval.ood_pref_eval ood.jsonl --bench mllmjudge saferlhfv visionarena --ckpts jepo.pt` |
| Appendix, grounding probe | `python -m eval.pope_probe --ckpts jepo.pt --out_jsonl probe.jsonl` |

The out-of-distribution run needs two downloads. `tools.ood_image_overlap` lists the items whose image is
also in the training data, pass its output as `--skip` to leave them out:

```bash
hf download ONE-Lab/MLLM-as-a-Judge --repo-type dataset --local-dir data/ood_candidates/mllm_judge \
    --revision a9d489d62b86bfc325dc25cf62dd3c695690f241
hf download lmarena-ai/VisionArena-Battle --repo-type dataset --local-dir data/ood_candidates/visionarena \
    --revision a41d58f15caa3e2d9685774153d2bc815b943d96
```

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
