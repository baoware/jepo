import argparse
import os

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from accelerate import Accelerator

from src.config import Config
from src.model import VL_JEPA
from src.losses import infonce_loss
from src.datasets import (
    DataCompDataset,
    DataCompYFCCDataset,
)

from dotenv import load_dotenv
import huggingface_hub

load_dotenv()
token = os.getenv("HF_TOKEN")
# Rank 0 only: concurrent login() races on the HF token store; other ranks use HF_TOKEN from env.
if token and int(os.environ.get("RANK", "0")) == 0:
    huggingface_hub.login(token=token)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_mixture",
        type=str,
        default="datacomp",
        choices=["datacomp", "datacomp_yfcc"],
        help="Which pretraining data setup to use. 'datacomp_yfcc' = VL-JEPA's "
        "single image-only stage over DataComp + YFCC15M mixed (the paper's "
        "pretrain); 'datacomp' = DataComp only.",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=None,
        help="Override cfg.num_frames (per-sample frame count used for "
        "image-as-video tiling; default 2).",
    )
    parser.add_argument(
        "--save_name",
        type=str,
        default=None,
        help="Override default output checkpoint name.",
    )
    parser.add_argument(
        "--total_steps_override",
        type=int,
        default=None,
        help="Override the per-process step count per epoch.",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=None,
        help="Override cfg.max_seq_len (Y-encoder) after apply_base_profile. "
        "VL-JEPA paper (arXiv:2512.10942) §3.1 uses 512, as does the config "
        "default.",
    )
    parser.add_argument(
        "--query_max_seq_len",
        type=int,
        default=None,
        help="Override cfg.query_max_seq_len (predictor query) after "
        "apply_base_profile. If --max_seq_len is set and this is omitted, "
        "it tracks --max_seq_len.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Override cfg.batch_size (per-GPU micro-batch; base profile "
        "default 16).",
    )
    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=1,
        help="Gradient accumulation steps. Effective optimizer batch = "
        "batch_size * num_gpus * grad_accum_steps. Use to recover the "
        "original effective batch under a small seq512 micro-batch.",
    )
    parser.add_argument(
        "--gather_negatives",
        action="store_true",
        help="All-gather InfoNCE target embeddings across GPUs so the "
        "negative pool is micro_batch * num_gpus instead of the per-GPU "
        "micro-batch.",
    )
    parser.add_argument(
        "--bidirectional_infonce",
        action="store_true",
        help="Use bidirectional (symmetric) InfoNCE, as in VL-JEPA §2. "
        "Default off uses the one-directional objective.",
    )
    parser.add_argument(
        "--lr_predictor",
        type=float,
        default=None,
        help="Override predictor base LR (base profile default 5e-5, the "
        "VL-JEPA §3.2 constant LR). The Y-encoder LR is kept at the paper's "
        "×0.05 multiplier of this value.",
    )
    parser.add_argument(
        "--datacomp_frac",
        type=float,
        default=0.37,
        help="datacomp_yfcc mixture: per-item probability of drawing from "
        "DataComp vs YFCC15M. Default 0.37 ~= 8.9M/(8.9M+15M) so one pass "
        "sees each source ~once.",
    )
    parser.add_argument(
        "--answer_template",
        type=str,
        default="task: sentence similarity | query: {a}",
        help="Y-encoder target wrapper ({a} placeholder). Default reproduces "
        "the baseline; pass '{a}' for the bare, no-prefix VL-JEPA form.",
    )
    parser.add_argument(
        "--y_encoder_source", type=str, default=None,
        help="HF id of the Y-encoder (default keeps config's EmbeddingGemma). "
        "Set to a second-base encoder, e.g. Qwen/Qwen3-Embedding-0.6B.",
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Path to a *_resume.pt checkpoint (model+optimizer+step) to "
        "resume from. The LR is constant, so resuming restores the optimizer "
        "state and runs the remaining steps on a freshly resampled stream.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    accelerator = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=args.grad_accum_steps,
    )

    cfg = Config().apply_base_profile()
    # CLI overrides must land before dataset construction reads cfg.
    cfg.data_mixture = args.data_mixture
    # Default STS prefix reproduces the baseline; "{a}" is the bare paper form.
    cfg.sft_answer_template = args.answer_template
    if args.y_encoder_source is not None:
        cfg.y_encoder_source = args.y_encoder_source
    if args.batch_size is not None:
        # set before total_steps (samples // batch_size // procs) so the sample budget is fixed
        cfg.batch_size = args.batch_size
    if args.num_frames is not None:
        cfg.num_frames = args.num_frames
    if args.lr_predictor is not None:
        # constant pretraining LR (VL-JEPA §3.2); Y-encoder at 0.05x
        cfg.lr_predictor = args.lr_predictor
        cfg.lr_y_encoder = 0.05 * args.lr_predictor
    # query length tracks --max_seq_len unless given separately
    if args.max_seq_len is not None:
        cfg.max_seq_len = args.max_seq_len
        cfg.query_max_seq_len = (
            args.query_max_seq_len
            if args.query_max_seq_len is not None
            else args.max_seq_len
        )
    elif args.query_max_seq_len is not None:
        cfg.query_max_seq_len = args.query_max_seq_len

    if accelerator.is_main_process:
        print(f"Baseline training on {accelerator.num_processes} GPUs...")
        print(f"Model: {cfg.x_encoder_source} + {cfg.predictor_source}")
        print(f"Data mixture: {cfg.data_mixture}")
        print(cfg.summary())
        print("----------")
        os.makedirs(cfg.output_dir, exist_ok=True)

    model = VL_JEPA(cfg)

    optimizer = optim.AdamW([
        {'params': filter(lambda p: p.requires_grad, model.predictor_model.parameters()),
         'lr': cfg.lr_predictor},
        {'params': model.predictor_head.parameters(), 'lr': cfg.lr_predictor},
        # x_proj is a trained connector (VL-JEPA §3.1); without it here it stays at random init.
        {'params': model.x_proj.parameters(), 'lr': cfg.lr_predictor},
        {'params': model.y_encoder.parameters(), 'lr': cfg.lr_y_encoder},
        {'params': model.y_proj.parameters(), 'lr': cfg.lr_y_encoder},
    ])

    if accelerator.is_main_process:
        print("Loading dataset...")
        print("----------")

    if cfg.data_mixture == "datacomp":
        dataset = DataCompDataset(cfg)
        dataloader = DataLoader(dataset, batch_size=cfg.batch_size, num_workers=0)
        total_steps = (12_800_000 // cfg.batch_size) // accelerator.num_processes
        default_save_stem = "baseline"

    elif cfg.data_mixture == "datacomp_yfcc":
        # DataComp (~8.9M) + YFCC15M (~15M) mixed; one pass ~ 24M samples.
        dataset = DataCompYFCCDataset(cfg, datacomp_frac=args.datacomp_frac)
        dataloader = DataLoader(dataset, batch_size=cfg.batch_size, num_workers=0)
        total_steps = (24_000_000 // cfg.batch_size) // accelerator.num_processes
        default_save_stem = "baseline_dc_yfcc"

    else:
        raise ValueError(f"unknown data_mixture: {cfg.data_mixture}")

    if args.total_steps_override is not None:
        total_steps = args.total_steps_override

    # Resume: constant LR, so model + optimizer + step is the full state; load before prepare().
    start_step = 0
    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        if accelerator.is_main_process:
            print(f"Resumed from {args.resume_from} at step "
                  f"{start_step}/{total_steps}")

    model, optimizer, dataloader = accelerator.prepare(
        model, optimizer, dataloader
    )

    save_stem = args.save_name.replace(".pt", "") if args.save_name else default_save_stem

    model.train()

    for epoch in range(cfg.epochs):
        total_loss = 0.0
        progress = tqdm(
            dataloader,
            total=total_steps,
            desc=f"Epoch {epoch + 1}/{cfg.epochs}",
            disable=not accelerator.is_main_process,
        )

        for batch_index, batch in enumerate(progress):
            with accelerator.accumulate(model):
                video = batch['video'].to(accelerator.device)
                q_ids = batch['q_ids'].to(accelerator.device)
                t_ids = batch['t_ids'].to(accelerator.device)
                t_mask = batch['t_mask'].to(accelerator.device)

                if accelerator.num_processes > 1:
                    pred_emb = model.module.forward_predictor(video, q_ids)
                    target_emb = model.module.forward_y_encoder(t_ids, t_mask)
                else:
                    pred_emb = model.forward_predictor(video, q_ids)
                    target_emb = model.forward_y_encoder(t_ids, t_mask)

                loss = infonce_loss(
                    pred_emb, target_emb, temperature=cfg.temperature,
                    gather_distributed=args.gather_negatives,
                    bidirectional=args.bidirectional_infonce,
                )

                # accelerate gates step and DDP sync to accumulation boundaries
                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()

            global_step = start_step + batch_index

            if accelerator.is_main_process:
                total_loss += loss.item()
                progress.set_postfix({"loss": f"{loss.item():.4f}",
                                      "step": f"{global_step}/{total_steps}"})

                # _latest.pt: raw state_dict for SFT/eval; _resume.pt: model + optimizer + step.
                if batch_index > 0 and batch_index % 500 == 0:
                    unwrapped_model = accelerator.unwrap_model(model)
                    torch.save(
                        unwrapped_model.state_dict(),
                        os.path.join(cfg.output_dir, f"{save_stem}_latest.pt"))
                    torch.save(
                        {"model": unwrapped_model.state_dict(),
                         "optimizer": optimizer.state_dict(),
                         "step": global_step},
                        os.path.join(cfg.output_dir, f"{save_stem}_resume.pt"))

            # streaming datasets need a manual stop
            if cfg.data_mixture in ("datacomp", "datacomp_yfcc") \
                    and total_steps is not None \
                    and global_step >= total_steps - 1:
                break

        if accelerator.is_main_process:
            denom = total_steps if total_steps else max(1, batch_index + 1)
            avg_loss = total_loss / denom
            print(f"Epoch {epoch + 1} complete. Average loss: {avg_loss:.4f}")

            unwrapped_model = accelerator.unwrap_model(model)
            save_path = os.path.join(
                cfg.output_dir, f"{save_stem}_epoch_{epoch + 1}.pt"
            )
            torch.save(unwrapped_model.state_dict(), save_path)
            print(f"Saved: {save_path}")
            torch.save(
                {"model": unwrapped_model.state_dict(),
                 "optimizer": optimizer.state_dict(),
                 "step": start_step + batch_index + 1},
                os.path.join(cfg.output_dir, f"{save_stem}_resume.pt"))
            print("----------")


if __name__ == "__main__":
    main()
