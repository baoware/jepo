"""VL-JEPA query-conditioned SFT: bidirectional InfoNCE on (image, query) -> answer pairs."""
from __future__ import annotations

import argparse
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from accelerate import Accelerator
from accelerate.utils import set_seed
from dotenv import load_dotenv
import huggingface_hub
from transformers import get_cosine_schedule_with_warmup

from src.config import Config
from src.model import VL_JEPA
from src.datasets import build_sft_mixture
from src.losses import infonce_loss
from train.preference import (
    build_optimizer,
    maybe_freeze_components,
    model_forward_predictor,
    model_forward_y_encoder,
    gather_with_grad,
)


def sft_collate(batch):
    return {
        "video": torch.stack([b["video"] for b in batch]),
        "q_ids": torch.stack([b["q_ids"] for b in batch]),
        "t_ids": torch.stack([b["t_ids"] for b in batch]),
        "t_mask": torch.stack([b["t_mask"] for b in batch]),
    }


def parse_args():
    cfg = Config().apply_sft_profile()
    p = argparse.ArgumentParser()
    p.add_argument("--load_from", required=True,
                   help="Pretrained baseline checkpoint to SFT on top of.")
    p.add_argument("--save_name", required=True)
    p.add_argument("--batch_size", type=int, default=cfg.batch_size)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=None,
                   help="Cap optimizer steps.")
    p.add_argument("--lr_predictor", type=float, default=cfg.lr_predictor)
    p.add_argument("--lr_y_encoder", type=float, default=cfg.lr_y_encoder)
    p.add_argument("--temperature", type=float, default=cfg.temperature)
    p.add_argument("--max_grad_norm", type=float, default=cfg.max_grad_norm)
    p.add_argument("--bidirectional", type=lambda s: s.lower() != "false",
                   default=True, help="Paper §2 bidirectional InfoNCE.")
    p.add_argument("--use_cross_gpu_negatives", type=lambda s: s.lower() != "false",
                   default=True)
    p.add_argument("--seed", type=int, default=cfg.seed)
    p.add_argument("--same_image_k", type=int, default=4,
                   help="If >1, pack K rows per image per batch so InfoNCE "
                        "in-batch negatives include (same image, different "
                        "question). Breaks the image-only shortcut and "
                        "forces query conditioning. batch_size must be a "
                        "multiple of K. With the hybrid sampler, parts "
                        "without per-row image keys (LLaVA) route to a "
                        "normal-batch pool in the same epoch.")
    p.add_argument("--sft_query_template", type=str,
                   default=cfg.sft_query_template,
                   help="Predictor-side query wrapper; {q} placeholder. "
                        "Default 'Question: {q} Answer:'. Pass '{q}' "
                        "for no wrapper.")
    p.add_argument("--sft_answer_template", type=str,
                   default=cfg.sft_answer_template,
                   help="Y-encoder answer wrapper; {a} placeholder. Default "
                        "'task: sentence similarity | query: {a}'. "
                        "Pass '{a}' for no wrapper.")
    p.add_argument("--y_encoder_source", type=str, default=cfg.y_encoder_source,
                   help="Y-encoder HF id. Default EmbeddingGemma; set to the "
                        "second-base encoder (e.g. Qwen/Qwen3-Embedding-0.6B) "
                        "to match a checkpoint pretrained with it.")
    p.add_argument("--sft_bucket_quotas", type=str, default=None,
                   help="JSON dict of per-bucket sampling quotas for "
                        "build_sft_mixture, e.g. "
                        "'{\"spine\":0.35,\"gqa\":0.50,\"descr\":0.10}'. "
                        "Renormalized over present parts; default keeps the "
                        "built-in blend.")
    p.add_argument("--sft_drop_spine_sources", type=str, default=None,
                   help="Comma list of Cauldron-spine sources to drop at load, "
                        "e.g. 'vsr' (its short answers collide as InfoNCE "
                        "negatives).")
    p.add_argument("--gqa_sft_dir", type=str, default=None,
                   help="Dir of the GQA SFT cache (gqa.diag.jsonl + img/); used "
                        "when sft_bucket_quotas gives gqa>0.")
    p.add_argument("--datacomp_sft_dir", type=str, default=None,
                   help="Dir of the DataComp anti-forget cache "
                        "(datacomp_antiforget.jsonl + img/); used when "
                        "sft_bucket_quotas gives datacomp>0.")
    p.add_argument("--yfcc_sft_dir", type=str, default=None,
                   help="Dir of the YFCC anti-forget cache "
                        "(yfcc_antiforget.jsonl + img/); used when "
                        "sft_bucket_quotas gives yfcc>0.")
    p.add_argument("--sft_gqa_cap", type=int, default=None,
                   help="Cap GQA to N examples (seed-0 subset) so it does not "
                        "dominate the VQA bucket, e.g. 150000.")
    p.add_argument("--freeze_predictor_embed", type=lambda s: s.lower() != "false",
                   default=False,
                   help="Re-freeze the Llama token embedding (262.67M) after the "
                        "component freeze. VL-JEPA S3.1's 490M trainable = the 8 "
                        "layers + head, so the embedding is a fixed init; "
                        "maybe_freeze_components unfreezes it as part of "
                        "predictor_model. Default False is how the released "
                        "checkpoints were trained.")
    p.add_argument("--resume_from", type=str, default=None,
                   help="Directory for epoch-granular resume state "
                        "(accelerate save_state: model+optimizer+scheduler+RNG "
                        "+ epoch/step sidecar). Saved at each epoch end; if it "
                        "holds state, training continues from the next epoch.")
    return p.parse_args()


def main():
    args = parse_args()
    load_dotenv()
    tok = os.getenv("HF_TOKEN")
    # Rank 0 only: concurrent login() races on the HF token store; other ranks use HF_TOKEN from env.
    if tok and int(os.environ.get("RANK", "0")) == 0:
        huggingface_hub.login(token=tok)

    accelerator = Accelerator(mixed_precision="bf16")
    set_seed(args.seed)

    cfg = Config().apply_sft_profile()
    cfg.seed = args.seed
    cfg.batch_size = args.batch_size
    cfg.lr_predictor = args.lr_predictor
    cfg.lr_y_encoder = args.lr_y_encoder
    cfg.temperature = args.temperature
    cfg.max_grad_norm = args.max_grad_norm
    cfg.sft_query_template = args.sft_query_template
    cfg.sft_answer_template = args.sft_answer_template
    cfg.y_encoder_source = args.y_encoder_source
    if args.sft_bucket_quotas:
        import json as _json
        cfg.sft_bucket_quotas = _json.loads(args.sft_bucket_quotas)
    if args.sft_drop_spine_sources:
        cfg.sft_drop_spine_sources = tuple(
            s.strip() for s in args.sft_drop_spine_sources.split(",")
            if s.strip())
    if args.gqa_sft_dir:
        cfg.gqa_sft_dir = args.gqa_sft_dir
    if args.datacomp_sft_dir:
        cfg.datacomp_sft_dir = args.datacomp_sft_dir
    if args.yfcc_sft_dir:
        cfg.yfcc_sft_dir = args.yfcc_sft_dir
    if args.sft_gqa_cap:
        cfg.sft_gqa_cap = args.sft_gqa_cap

    if accelerator.is_main_process:
        print(f"SFT | objective=bidirectional-InfoNCE({args.bidirectional}) "
              f"| seed={args.seed} | {cfg.summary()}")
        os.makedirs(cfg.output_dir, exist_ok=True)

    model = VL_JEPA(cfg)
    if not os.path.exists(args.load_from):
        raise FileNotFoundError(args.load_from)
    model.load_state_dict(torch.load(args.load_from, map_location="cpu"))
    maybe_freeze_components(model, cfg.freeze_predictor, cfg.freeze_y_encoder)

    # maybe_freeze_components unfroze the token embedding; re-freeze before build_optimizer.
    if args.freeze_predictor_embed:
        for p in model.predictor_embed.parameters():
            p.requires_grad = False

    optimizer = build_optimizer(model, cfg)
    if accelerator.is_main_process:
        groups = {
            "x_encoder":      sum(p.numel() for p in model.x_encoder.parameters()      if p.requires_grad),
            "x_proj":         sum(p.numel() for p in model.x_proj.parameters()         if p.requires_grad),
            "predictor":      sum(p.numel() for p in model.predictor_model.parameters() if p.requires_grad),
            "predictor_head": sum(p.numel() for p in model.predictor_head.parameters() if p.requires_grad),
            "y_encoder":      sum(p.numel() for p in model.y_encoder.parameters()      if p.requires_grad),
            "y_proj":         sum(p.numel() for p in model.y_proj.parameters()         if p.requires_grad),
        }
        print("Trainable params per component (post-freeze):")
        for k, v in groups.items():
            mark = "trained" if v else "FROZEN"
            print(f"  {k:16s} {v/1e6:8.3f}M  ({mark})")
        print(f"Optimizer param groups: {len(optimizer.param_groups)}")

    dataset, desc, weights = build_sft_mixture(cfg)
    if accelerator.is_main_process:
        print(f"SFT data: {desc}")
    sampler = None
    batch_sampler = None
    if args.same_image_k > 1:
        # K questions per image where an image has >= K turns, normal batches for the rest.
        from src.datasets import (build_image_to_indices,
                                  HybridSameImageBatchSampler)
        img_to_idx, normal_idx = build_image_to_indices(
            dataset, k_per_image=args.same_image_k)
        batch_sampler = HybridSameImageBatchSampler(
            img_to_idx, normal_idx, batch_size=cfg.batch_size,
            k_per_image=args.same_image_k, seed=args.seed)
        if accelerator.is_main_process:
            print(f"SFT: hybrid same-image batching K={args.same_image_k} -> "
                  f"{len(batch_sampler)} batches/epoch "
                  f"(batch_size={cfg.batch_size} = "
                  f"{batch_sampler.n_images_per_batch} images x "
                  f"{args.same_image_k} q/image when K-packed).")
    elif weights is not None:
        from torch.utils.data import WeightedRandomSampler
        sampler = WeightedRandomSampler(
            weights, num_samples=len(weights), replacement=True)
    if batch_sampler is not None:
        loader = DataLoader(
            dataset, batch_sampler=batch_sampler,
            num_workers=4, pin_memory=True, collate_fn=sft_collate,
        )
    else:
        loader = DataLoader(
            dataset, batch_size=cfg.batch_size,
            shuffle=(sampler is None), sampler=sampler,
            num_workers=4, pin_memory=True,
            drop_last=True, collate_fn=sft_collate,
        )

    total_steps = (args.max_steps if args.max_steps is not None
                   else len(loader) * args.epochs)
    # Prepared schedulers advance num_processes ticks per step(), so scale the horizon to match.
    sched_horizon = total_steps * accelerator.num_processes
    sched = get_cosine_schedule_with_warmup(
        optimizer, int(0.1 * sched_horizon), sched_horizon)

    model, optimizer, loader, sched = accelerator.prepare(
        model, optimizer, loader, sched)

    # Epoch-granular resume: accelerate state plus next_epoch/step from the sidecar json.
    step = 0
    start_epoch = 0
    _resume_meta = (os.path.join(args.resume_from, "sft_resume_meta.json")
                    if args.resume_from else None)
    if _resume_meta and os.path.exists(_resume_meta):
        accelerator.load_state(args.resume_from)
        import json as _json
        with open(_resume_meta) as _f:
            _m = _json.load(_f)
        start_epoch = int(_m.get("next_epoch", 0))
        step = int(_m.get("step", 0))
        if accelerator.is_main_process:
            print(f"RESUMING from {args.resume_from}: "
                  f"start_epoch={start_epoch} step={step}")
    elif args.resume_from and accelerator.is_main_process:
        os.makedirs(args.resume_from, exist_ok=True)
        print(f"No resume state in {args.resume_from} -> FRESH start")

    model.train()
    for epoch in range(start_epoch, args.epochs):
        prog = tqdm(loader, total=len(loader),
                    disable=not accelerator.is_main_process,
                    desc=f"SFT epoch {epoch+1}")
        running = 0.0
        for batch in prog:
            video = batch["video"].to(accelerator.device)
            q_ids = batch["q_ids"].to(accelerator.device)
            t_ids = batch["t_ids"].to(accelerator.device)
            t_mask = batch["t_mask"].to(accelerator.device)

            optimizer.zero_grad()
            pred = model_forward_predictor(model, accelerator, video, q_ids)
            tgt = model_forward_y_encoder(model, accelerator, t_ids, t_mask)
            if args.use_cross_gpu_negatives:
                pred = gather_with_grad(pred, accelerator)
                tgt = gather_with_grad(tgt, accelerator)
            loss = infonce_loss(pred, tgt, temperature=cfg.temperature,
                                reduction="mean",
                                bidirectional=args.bidirectional)
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            sched.step()
            step += 1
            if accelerator.is_main_process:
                running += loss.item()
                prog.set_postfix(loss=f"{running/step:.4f}",
                                 step=f"{step}/{total_steps}",
                                 lr=f"{sched.get_last_lr()[0]:.2e}")
            if step >= total_steps:
                break
        if accelerator.is_main_process:
            ep_out = os.path.join(
                cfg.output_dir,
                args.save_name.replace(".pt", f"_epoch{epoch + 1}.pt"))
            torch.save(accelerator.unwrap_model(model).state_dict(), ep_out)
            print(f"Saved SFT epoch {epoch + 1} checkpoint: {ep_out}")
        # save_state is collective: all ranks call it.
        if args.resume_from:
            accelerator.save_state(args.resume_from)
            if accelerator.is_main_process:
                import json as _json
                with open(os.path.join(args.resume_from,
                                       "sft_resume_meta.json"), "w") as _f:
                    _json.dump({"next_epoch": epoch + 1, "step": step}, _f)
                print(f"Saved resume state -> {args.resume_from} "
                      f"(next_epoch={epoch + 1})")
        if step >= total_steps:
            break

    if accelerator.is_main_process:
        out = os.path.join(cfg.output_dir, args.save_name)
        torch.save(accelerator.unwrap_model(model).state_dict(), out)
        print(f"Saved SFT checkpoint: {out}")


if __name__ == "__main__":
    main()
