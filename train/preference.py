import argparse
import os

import torch
import torch.optim as optim
import torch.distributed.nn.functional as dist_nn
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm
from accelerate import Accelerator
from accelerate.utils import set_seed
from dotenv import load_dotenv
import huggingface_hub
from transformers import get_cosine_schedule_with_warmup

from src.config import Config
from src.model import VL_JEPA
from src.datasets import (
    RLHFDataset,
    LLaVARLHFDataset,
    SafeVLDataset,
    VLFeedbackPrefDataset,
    MMRLHFDataset,
    CauldronHeldEvalDataset,
    CauldronDescrHeldEvalDataset,
    LLaVAHeldEvalDataset,
    OpenImagesHeldEvalDataset,
)
from src.losses import (
    infonce_loss,
    jepo_loss,
    triplet_margin_loss,
    latent_exp_loss,
    latent_ipo_loss,
    latent_cosreg_loss,
    latent_pointbce_loss,
    latent_dpo_loss,
    ref_kl_loss,
    pref_infonce_loss,
    jepo_alpha_loss,
)


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y", "t"}:
        return True
    if value in {"false", "0", "no", "n", "f"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def alignment_collate(batch):
    out = {}
    keys = ["video", "q_ids", "win_ids", "win_mask", "lose_ids", "lose_mask"]

    for key in keys:
        exemplar = next(item[key] for item in batch if key in item)
        values = []
        for item in batch:
            if key in item:
                values.append(item[key])
            else:
                values.append(torch.zeros_like(exemplar))

        out[key] = torch.stack(values)

    return out


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(values.dtype)
    denom = mask.sum().clamp_min(1.0)
    return (values * mask).sum() / denom


def gather_with_grad(tensor: torch.Tensor, accelerator: Accelerator) -> torch.Tensor:
    if accelerator.num_processes == 1:
        return tensor
    gathered = dist_nn.all_gather(tensor)
    return torch.cat(list(gathered), dim=0)


def build_sampling_weights(lengths):
    # 4 anchor + 5 pref sets: anchor gets a fixed 30% (the ~125K anchor rows would otherwise
    # drown preference); row-proportional within each side, so the pref caps set pref proportions.
    if len(lengths) != 9:
        raise ValueError(
            f"anchored-mix expects 9 datasets (4 anchor + 5 pref), "
            f"got {len(lengths)}")
    anchor_total = sum(lengths[:4])
    pref_total = sum(lengths[4:])
    anchor_frac = 0.30
    quotas = (
        [anchor_frac * (n / anchor_total) for n in lengths[:4]] +
        [(1.0 - anchor_frac) * (n / pref_total) for n in lengths[4:]]
    )

    weights = []
    for quota, length in zip(quotas, lengths):
        if length:   # a source capped to 0 (V3_CAP_<name>=0) contributes no rows
            weights.extend([quota / length] * length)
    return weights


# Frozen Y-encoder is JEPO's default (paper §2, Fig. 1a): it preserves grounding.
def maybe_freeze_components(
        model: VL_JEPA,
        freeze_predictor: bool,
        freeze_y_encoder: bool,
    ) -> None:
        # x_proj trains with the predictor.
        for param in model.x_proj.parameters():
            param.requires_grad = not freeze_predictor

        for param in model.predictor_model.parameters():
            param.requires_grad = not freeze_predictor

        for param in model.predictor_head.parameters():
            param.requires_grad = not freeze_predictor

        for param in model.y_encoder.parameters():
            param.requires_grad = not freeze_y_encoder

        for param in model.y_proj.parameters():
            param.requires_grad = not freeze_y_encoder

def build_optimizer(model: VL_JEPA, cfg: Config) -> optim.Optimizer:
    param_groups = []

    x_proj_params = [p for p in model.x_proj.parameters() if p.requires_grad]
    if x_proj_params:
        param_groups.append(
            {
                "params": x_proj_params,
                "lr": cfg.lr_predictor,
            }
        )

    predictor_params = [p for p in model.predictor_model.parameters() if p.requires_grad]
    if predictor_params:
        param_groups.append(
            {
                "params": predictor_params,
                "lr": cfg.lr_predictor,
            }
        )

    predictor_head_params = [p for p in model.predictor_head.parameters() if p.requires_grad]
    if predictor_head_params:
        param_groups.append(
            {
                "params": predictor_head_params,
                "lr": cfg.lr_predictor,
            }
        )

    y_params = [p for p in model.y_encoder.parameters() if p.requires_grad]
    if y_params:
        param_groups.append(
            {
                "params": y_params,
                "lr": cfg.lr_y_encoder,
            }
        )

    y_proj_params = [p for p in model.y_proj.parameters() if p.requires_grad]
    if y_proj_params:
        param_groups.append(
            {
                "params": y_proj_params,
                "lr": cfg.lr_y_encoder,
            }
        )

    return optim.AdamW(param_groups, weight_decay=0.01)


def model_forward_predictor(model, accelerator: Accelerator, video: torch.Tensor, q_ids: torch.Tensor) -> torch.Tensor:
    if accelerator.num_processes > 1:
        return model.module.forward_predictor(video, q_ids)
    return model.forward_predictor(video, q_ids)


def model_forward_y_encoder(model, accelerator: Accelerator, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if accelerator.num_processes > 1:
        return model.module.forward_y_encoder(ids, mask)
    return model.forward_y_encoder(ids, mask)


def parse_args():
    cfg = Config().apply_alignment_profile()
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--loss_type",
        type=str,
        default="jepo",
        choices=["jepo", "infonce", "triplet-margin", "latent-exp", "latent-ipo",
                 "latent-cosreg", "latent-pointbce", "latent-dpo",
                 "pref-infonce", "jepo-alpha"],
        help="Preference objective. Default 'jepo' is the paper's headline "
             "method (logistic margin on the cosine gap, Eq. 4).",
    )
    parser.add_argument("--load_from", type=str, required=True, help="Path to pretrained baseline checkpoint.")
    parser.add_argument("--save_name", type=str, required=True, help="Output checkpoint filename.")

    parser.add_argument("--beta", type=float, default=cfg.beta, help="Preference reward scale.")
    parser.add_argument("--gamma", type=float, default=cfg.gamma,
                        help="Preference target margin. For jepo/latent-exp/"
                             "latent-ipo the effective margin is gamma/beta; for "
                             "triplet-margin it is the raw hinge margin.")
    parser.add_argument("--lambda_reg", type=float, default=cfg.lambda_reg, help="InfoNCE regularization weight.")
    parser.add_argument("--pref_weight", type=float, default=cfg.pref_weight, help="Global weight on the preference term.")
    parser.add_argument("--alpha", type=float, default=0.0,
                        help="jepo-alpha only: AlphaPO-style reward shape; 0 = JEPO.")
    parser.add_argument("--dpo_tau", type=float, default=0.01,
                        help="latent-dpo only: policy temperature, pi = softmax(s/tau). "
                             "0.01 matches CLIP's logit scale in Afzali et al.")
    parser.add_argument("--ref_kl_weight", type=float, default=0.0,
                        help="latent-dpo only: weight on Afzali et al.'s KL(pi || pi_ref) "
                             "regularizer over in-batch candidates on the anchor rows. 0=off.")
    parser.add_argument("--temperature", type=float, default=cfg.temperature, help="InfoNCE temperature.")
    parser.add_argument("--max_grad_norm", type=float, default=cfg.max_grad_norm, help="Gradient clipping norm.")

    parser.add_argument(
        "--freeze_y_encoder",
        type=str2bool,
        default=True,
        help="Freeze the Y-Encoder during preference training. True is JEPO's "
             "default and is what preserves grounding (paper §2, Fig. 1a). Pass "
             "false for the trained-encoder ablation.",
    )

    parser.add_argument(
        "--freeze_predictor",
        type=str2bool,
        default=False,
        help="Freeze predictor during alignment.",
    )

    parser.add_argument(
        "--freeze_predictor_embed",
        type=str2bool,
        default=False,
        help="Re-freeze the Llama token embedding (262.67M) after the "
             "component freeze. VL-JEPA §3.1's 490M trainable = the 8 layers "
             "+ head, so the embedding is a fixed init; maybe_freeze_components "
             "unfreezes it as part of predictor_model. Default False is how "
             "the released checkpoints were trained.",
    )

    parser.add_argument(
        "--sampling_mode",
        type=str,
        default="anchored-mix",
        choices=["anchored-mix"],
    )


    parser.add_argument(
        "--use_cross_gpu_negatives",
        type=str2bool,
        default=True,
        help="Use differentiable cross-GPU gather for InfoNCE regularizer.",
    )


    parser.add_argument("--batch_size_alignment", type=int, default=cfg.batch_size)
    parser.add_argument("--epochs_alignment", type=int, default=cfg.epochs)
    parser.add_argument(
        "--max_steps", type=int, default=None,
        help="Optional global step cap across epochs.",
    )
    parser.add_argument(
        "--save_per_epoch", type=str2bool, default=False,
        help="If true, also save a checkpoint after each epoch (suffix _epochN).",
    )
    parser.add_argument("--lr_alignment", type=float, default=cfg.lr_predictor)
    parser.add_argument("--lr_y_encoder_alignment", type=float, default=cfg.lr_y_encoder)
    parser.add_argument("--y_encoder_source", type=str, default=cfg.y_encoder_source,
                        help="Y-encoder HF id; must match the checkpoint's pretrain "
                             "(e.g. Qwen/Qwen3-Embedding-0.6B for the second base).")

    parser.add_argument("--seed", type=int, default=cfg.seed)
    return parser.parse_args()


def apply_alignment_overrides(cfg: Config, args) -> Config:
    cfg.beta = args.beta
    cfg.gamma = args.gamma
    cfg.lambda_reg = args.lambda_reg
    cfg.temperature = args.temperature
    cfg.max_grad_norm = args.max_grad_norm
    cfg.batch_size = args.batch_size_alignment
    cfg.epochs = args.epochs_alignment
    cfg.max_steps = args.max_steps
    cfg.save_per_epoch = args.save_per_epoch
    cfg.lr_predictor = args.lr_alignment
    cfg.lr_y_encoder = args.lr_y_encoder_alignment
    cfg.freeze_y_encoder = args.freeze_y_encoder
    cfg.freeze_predictor = args.freeze_predictor
    cfg.freeze_predictor_embed = args.freeze_predictor_embed
    cfg.sampling_mode = args.sampling_mode
    cfg.seed = args.seed
    cfg.use_cross_gpu_negatives = args.use_cross_gpu_negatives
    cfg.pref_weight = args.pref_weight
    cfg.y_encoder_source = args.y_encoder_source

    return cfg


def main():
    args = parse_args()

    load_dotenv()
    token = os.getenv("HF_TOKEN")
    # Rank 0 only: concurrent login() races on the HF token store; other ranks use HF_TOKEN from env.
    if token and int(os.environ.get("RANK", "0")) == 0:
        huggingface_hub.login(token=token)

    accelerator = Accelerator(mixed_precision="bf16")
    set_seed(args.seed)

    cfg = apply_alignment_overrides(Config().apply_alignment_profile(), args)

    if accelerator.is_main_process:
        print(f"Alignment | loss={args.loss_type} | sampling={cfg.sampling_mode} "
              f"| seed={args.seed}")
        print(
            f"beta={cfg.beta} | gamma={cfg.gamma} | lambda={cfg.lambda_reg} | "
            f"freeze_y={cfg.freeze_y_encoder}"
        )
        print(cfg.summary())
        print("----------")
        os.makedirs(cfg.output_dir, exist_ok=True)

    model = VL_JEPA(cfg)
    if not os.path.exists(args.load_from):
        raise FileNotFoundError(f"Checkpoint not found at {args.load_from}")

    if accelerator.is_main_process:
        print(f"Loading pretrained baseline from {args.load_from}")
        print("----------")

    state_dict = torch.load(args.load_from, map_location="cpu")
    model.load_state_dict(state_dict)

    # latent-dpo reference: frozen copy of the loaded SFT model, never prepared.
    ref_model = None
    if args.loss_type == "latent-dpo":
        ref_model = VL_JEPA(cfg)
        ref_model.load_state_dict(state_dict)
        ref_model.to(accelerator.device).eval()
        for p in ref_model.parameters():
            p.requires_grad = False
        if accelerator.is_main_process:
            print("Loaded FROZEN reference model for latent-dpo")

    maybe_freeze_components(
        model,
        cfg.freeze_predictor,
        cfg.freeze_y_encoder,
    )

    # maybe_freeze_components unfroze the token embedding; re-freeze before build_optimizer.
    if cfg.freeze_predictor_embed:
        for p in model.predictor_embed.parameters():
            p.requires_grad = False
        if accelerator.is_main_process:
            n_pred = sum(p.numel() for p in model.predictor_model.parameters()
                         if p.requires_grad)
            print(f"freeze_predictor_embed ON: predictor trainable {n_pred/1e6:.2f}M")
            print("----------")

    optimizer = build_optimizer(model, cfg)

    if cfg.sampling_mode == "anchored-mix":
        if accelerator.is_main_process:
            print("anchored-mix: 4 held-anchor + 5 pref "
                  "(RLHF-V 5K / LLaVA-RLHF / VLFeedback-VF 23K / "
                  "MM-RLHF ex-safety 10K / SPA-VL 50K); length filter "
                  "via V3_MAX_CHOSEN_RATIO (unset = off, full dataset)")
            print("----------")

        anchor_spine = CauldronHeldEvalDataset(cfg, split="test",
                                                bucket="spine", role="anchor")
        anchor_descr = CauldronDescrHeldEvalDataset(cfg, split="test",
                                                     role="anchor")
        anchor_llava = LLaVAHeldEvalDataset(cfg, split="test", role="anchor")
        anchor_oi = OpenImagesHeldEvalDataset(cfg, split="test", role="anchor")

        # Chosen/rejected length-ratio filter, off unless V3_MAX_CHOSEN_RATIO is set.
        _lbenv = os.environ.get("V3_MAX_CHOSEN_RATIO", "")
        LB = float(_lbenv) if _lbenv else None

        # Per-source caps set the mixture composition; V3_CAP_<name> overrides for the composition ablation.
        def _cap(name, default):
            v = os.environ.get(f"V3_CAP_{name}", "").strip()
            return int(v) if v else default

        # Train on the image-disjoint train partition; eval_retrieval_rank scores the held one.
        _held = "train"
        dataset_rlhfv = RLHFDataset(cfg, split="train", firewall=True, held_split=_held,
                                     cap=_cap("RLHFV", 5000), seed=0,
                                     max_chosen_ratio=LB)
        dataset_llavarlhf = LLaVARLHFDataset(cfg, split="train", firewall=True, held_split=_held,
                                              cap=_cap("LLAVARLHF", None),
                                              seed=0,
                                              max_chosen_ratio=LB)
        _chesf_vlf = os.environ.get("VLF_CHES_FILTER", "")  # all-source overlap filter
        dataset_vlf = VLFeedbackPrefDataset(
            cfg, split="train",
            aspect_pairs=(("Visual Faithfulness", "Helpfulness"),),
            firewall=True,
            id_prefix_drop=("svit-", "llava-", "LLaVAMed", "PMC-VQA",
                            "comvint", "PCAEVAL"),
            cap=_cap("VLF", None), seed=0, held_split=_held,
            overlap_keep_path=(_chesf_vlf or None))
        dataset_mmrlhf = MMRLHFDataset(cfg, split="train", firewall=True,
                                        id_prefix_drop=("cauldron/", "safety/"),
                                        cap=_cap("MMRLHF", 10000), seed=0,
                                        image_prefix_drop=("safety/",),
                                        max_chosen_ratio=LB)
        _chesf = os.environ.get("CHES_FILTER", "")  # path to overlap keep-mask (off = unset)
        dataset_spavl = SafeVLDataset(cfg, split="train", firewall=True,
                                       cap=_cap("SPAVL", 50000), seed=0,
                                       max_chosen_ratio=LB,
                                       overlap_keep_path=(_chesf or None))

        ordered = [
            anchor_spine, anchor_descr, anchor_llava, anchor_oi,
            dataset_rlhfv, dataset_llavarlhf, dataset_vlf,
            dataset_mmrlhf, dataset_spavl,
        ]
        combined_dataset = ConcatDataset(ordered)
        lengths = [len(d) for d in ordered]
        # a source deliberately capped to 0 (V3_CAP_<name>=0) may be empty; any other empty source is a data error
        names = ["spine", "descr", "llava", "oi", "RLHFV", "LLAVARLHF", "VLF", "MMRLHF", "SPAVL"]
        if any(n == 0 and _cap(k, None) != 0 for k, n in zip(names, lengths)):
            raise RuntimeError(f"empty preference/anchor source: {dict(zip(names, lengths))}")
    else:
        raise ValueError(f"unknown sampling_mode: {cfg.sampling_mode}")

    weights = build_sampling_weights(lengths)

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
    )

    dataloader = DataLoader(
        combined_dataset,
        batch_size=cfg.batch_size,
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        collate_fn=alignment_collate,
    )

    num_training_steps = len(dataloader) * cfg.epochs
    num_warmup_steps = int(0.1 * num_training_steps)
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    model, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, dataloader, lr_scheduler
    )

    global_step = 0
    for epoch in range(cfg.epochs):
        model.train()
        running_total = 0.0
        running_nce = 0.0
        running_pref = 0.0
        running_pref_fraction = 0.0

        progress = tqdm(
            dataloader,
            total=len(dataloader),
            desc=f"Epoch {epoch + 1}/{cfg.epochs}",
            disable=not accelerator.is_main_process,
        )

        for step, batch in enumerate(progress):
            if cfg.max_steps is not None and global_step >= cfg.max_steps:
                if accelerator.is_main_process:
                    print(f"max_steps={cfg.max_steps} reached; stopping early")
                break
            video = batch["video"].to(accelerator.device)
            q_ids = batch["q_ids"].to(accelerator.device)
            win_ids = batch["win_ids"].to(accelerator.device)
            win_mask = batch["win_mask"].to(accelerator.device)
            lose_ids = batch["lose_ids"].to(accelerator.device)
            lose_mask = batch["lose_mask"].to(accelerator.device)

            optimizer.zero_grad()

            pred_emb = model_forward_predictor(model, accelerator, video, q_ids)
            win_emb = model_forward_y_encoder(model, accelerator, win_ids, win_mask)
            lose_emb = model_forward_y_encoder(model, accelerator, lose_ids, lose_mask)

            # preference rows: chosen != rejected
            pref_mask = (win_ids != lose_ids).any(dim=-1)
            pref_fraction = pref_mask.float().mean()

            if cfg.use_cross_gpu_negatives:
                all_pred = gather_with_grad(pred_emb, accelerator)
                all_win = gather_with_grad(win_emb, accelerator)
            else:
                all_pred = pred_emb
                all_win = win_emb

            # anchor term over the whole minibatch (paper Eq. 5).
            loss_nce = infonce_loss(all_pred, all_win, temperature=cfg.temperature, reduction="mean")
            loss_pref = pred_emb.new_zeros(())

            # Paper Eq. 6: pref_weight * L_pref (preference rows only) + lambda_reg * L_anchor.

            if args.loss_type == "infonce":
                loss = loss_nce

            elif args.loss_type == "triplet-margin":
                pref_vec = triplet_margin_loss(
                    pred_emb, win_emb, lose_emb, margin=cfg.gamma, reduction="none"
                )

                loss_pref = masked_mean(pref_vec, pref_mask)

                loss = cfg.pref_weight * loss_pref + cfg.lambda_reg * loss_nce

            elif args.loss_type == "jepo":
                pref_vec = jepo_loss(
                    pred_emb,
                    win_emb,
                    lose_emb,
                    beta=cfg.beta,
                    gamma=cfg.gamma,
                    reduction="none",
                )

                loss_pref = masked_mean(pref_vec, pref_mask)

                loss = cfg.pref_weight * loss_pref + cfg.lambda_reg * loss_nce

            elif args.loss_type == "latent-exp":
                pref_vec = latent_exp_loss(
                    pred_emb,
                    win_emb,
                    lose_emb,
                    beta=cfg.beta,
                    gamma=cfg.gamma,
                    reduction="none",
                )

                loss_pref = masked_mean(pref_vec, pref_mask)

                loss = cfg.pref_weight * loss_pref + cfg.lambda_reg * loss_nce

            elif args.loss_type == "latent-ipo":
                pref_vec = latent_ipo_loss(
                    pred_emb,
                    win_emb,
                    lose_emb,
                    beta=cfg.beta,
                    gamma=cfg.gamma,
                    reduction="none",
                )

                loss_pref = masked_mean(pref_vec, pref_mask)

                loss = cfg.pref_weight * loss_pref + cfg.lambda_reg * loss_nce

            elif args.loss_type == "latent-cosreg":
                pref_vec = latent_cosreg_loss(
                    pred_emb,
                    win_emb,
                    lose_emb,
                    reduction="none",
                )

                loss_pref = masked_mean(pref_vec, pref_mask)

                loss = cfg.pref_weight * loss_pref + cfg.lambda_reg * loss_nce

            elif args.loss_type == "latent-pointbce":
                pref_vec = latent_pointbce_loss(
                    pred_emb,
                    win_emb,
                    lose_emb,
                    beta=cfg.beta,
                    reduction="none",
                )

                loss_pref = masked_mean(pref_vec, pref_mask)

                loss = cfg.pref_weight * loss_pref + cfg.lambda_reg * loss_nce

            elif args.loss_type == "pref-infonce":
                pref_vec = pref_infonce_loss(
                    pred_emb, win_emb, lose_emb, temperature=cfg.temperature, reduction="none",
                )
                loss_pref = masked_mean(pref_vec, pref_mask)
                loss = cfg.pref_weight * loss_pref + cfg.lambda_reg * loss_nce

            elif args.loss_type == "jepo-alpha":
                pref_vec = jepo_alpha_loss(
                    pred_emb, win_emb, lose_emb, beta=cfg.beta, gamma=cfg.gamma,
                    alpha=args.alpha, reduction="none",
                )
                loss_pref = masked_mean(pref_vec, pref_mask)
                loss = cfg.pref_weight * loss_pref + cfg.lambda_reg * loss_nce

            elif args.loss_type == "latent-dpo":
                # no autocast: the policy's forward_predictor runs outside accelerate's autocast too
                with torch.no_grad():
                    ref_pred = ref_model.forward_predictor(video, q_ids)
                    if cfg.freeze_y_encoder:
                        ref_win, ref_lose = win_emb.detach(), lose_emb.detach()
                    else:
                        ref_win = ref_model.forward_y_encoder(win_ids, win_mask)
                        ref_lose = ref_model.forward_y_encoder(lose_ids, lose_mask)

                pref_vec = latent_dpo_loss(
                    pred_emb, win_emb, lose_emb, ref_pred, ref_win, ref_lose,
                    beta=cfg.beta, tau=args.dpo_tau, reduction="none",
                )
                loss_pref = masked_mean(pref_vec, pref_mask)
                loss = cfg.pref_weight * loss_pref + cfg.lambda_reg * loss_nce

                # Afzali et al.'s L_reg: KL to the reference on anchor rows over in-batch chosen candidates
                loss_kl = pred_emb.new_zeros(())
                if args.ref_kl_weight > 0 and (~pref_mask).any():
                    kl_vec = ref_kl_loss(
                        pred_emb[~pref_mask], win_emb, ref_pred[~pref_mask], ref_win,
                        tau=args.dpo_tau, reduction="none",
                    )
                    loss_kl = kl_vec.mean()
                    loss = loss + args.ref_kl_weight * loss_kl
                if global_step == 0 and accelerator.is_main_process:
                    # policy == reference at step 0: expect pref = log 2 = 0.6931 and kl = 0
                    print(f"latent-dpo step0 check: pref={loss_pref.item():.4f} "
                          f"kl={loss_kl.item():.6f}")

            else:
                raise ValueError(f"Unsupported loss_type: {args.loss_type}")

            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            lr_scheduler.step()

            if accelerator.is_main_process:
                running_total += loss.item()
                running_nce += loss_nce.item()
                running_pref += loss_pref.item() if loss_pref.ndim == 0 else float(loss_pref.mean().item())
                running_pref_fraction += pref_fraction.item()

                progress.set_postfix(
                    loss=f"{running_total / (step + 1):.4f}",
                    nce=f"{running_nce / (step + 1):.4f}",
                    pref=f"{running_pref / (step + 1):.4f}",
                    pref_frac=f"{running_pref_fraction / (step + 1):.2f}",
                    lr=f"{lr_scheduler.get_last_lr()[0]:.2e}",
                )

            global_step += 1

        if accelerator.is_main_process:
            unwrapped_model = accelerator.unwrap_model(model)
            save_path = os.path.join(cfg.output_dir, args.save_name)
            torch.save(unwrapped_model.state_dict(), save_path)
            print(f"Saved: {save_path}")
            if getattr(cfg, "save_per_epoch", False):
                root, ext = os.path.splitext(save_path)
                epoch_path = f"{root}_epoch{epoch+1}{ext}"
                torch.save(unwrapped_model.state_dict(), epoch_path)
                print(f"Saved epoch ckpt: {epoch_path}")

        if cfg.max_steps is not None and global_step >= cfg.max_steps:
            break


if __name__ == "__main__":
    main()