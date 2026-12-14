import torch
import torch.nn.functional as F

# reduce a per-example loss
def _apply_reduction(loss: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "none":
        return loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    raise ValueError(f"Unsupported reduction: {reduction}")

# InfoNCE: match each prediction to its own target, push it away from the rest of the batch
# -log( exp(s_ii / t) / sum_j exp(s_ij / t) ), s_ij = cos(prediction i, target j)
# used for pretraining, SFT, and as the JEPO anchor (JEPO Eq. 5)
def infonce_loss(pred_embeddings, target_embeddings, temperature=0.07,
                 reduction="mean", gather_distributed=False,
                 bidirectional=False):
    # normalize so the dot product is cosine similarity
    pred_norm = F.normalize(pred_embeddings, p=2, dim=-1)
    target_norm = F.normalize(target_embeddings, p=2, dim=-1)

    local_bs = pred_norm.shape[0]

    # optionally use the other GPUs' targets as extra negatives
    use_gather = (
        gather_distributed
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )

    if use_gather:
        from torch.distributed.nn.functional import all_gather as _ag
        rank = torch.distributed.get_rank()
        # this all_gather keeps gradients
        all_target = torch.cat(_ag(target_norm), dim=0)  # [world*B, Dim]
        # correct match for local row i is global row rank*B + i
        labels = torch.arange(local_bs, device=pred_norm.device) + rank * local_bs
        logits_p2t = torch.matmul(pred_norm, all_target.T) / temperature  # [B, W*B]
        loss = F.cross_entropy(logits_p2t, labels, reduction="none")
        # bi-directional: also match each target to its prediction (VL-JEPA Sec. 2)
        if bidirectional:
            all_pred = torch.cat(_ag(pred_norm), dim=0)  # [world*B, Dim]
            logits_t2p = torch.matmul(target_norm, all_pred.T) / temperature
            loss_t2p = F.cross_entropy(logits_t2p, labels, reduction="none")
            loss = 0.5 * (loss + loss_t2p)
    else:
        # similarity matrix [B, B], correct match is the diagonal
        logits = torch.matmul(pred_norm, target_norm.T) / temperature
        labels = torch.arange(local_bs, device=pred_norm.device)
        loss = F.cross_entropy(logits, labels, reduction="none")
        # bi-directional: also match each target to its prediction (VL-JEPA Sec. 2)
        if bidirectional:
            loss_t2p = F.cross_entropy(logits.T, labels, reduction="none")
            loss = 0.5 * (loss + loss_t2p)

    return _apply_reduction(loss, reduction)


# JEPO: push the chosen response closer to the prediction than the rejected one, by a margin
# -logsigmoid(beta * (s_w - s_l) - gamma)  (JEPO Eq. 4)
def jepo_loss(pred_emb, win_emb, lose_emb, beta=5.0, gamma=1.0, reduction="none"):
    # normalize everything
    pred_norm = F.normalize(pred_emb, p=2, dim=-1)
    win_norm = F.normalize(win_emb, p=2, dim=-1)
    lose_norm = F.normalize(lose_emb, p=2, dim=-1)

    # cosine similarity to each response (JEPO Eq. 1)
    sim_win = torch.sum(pred_norm * win_norm, dim=-1)
    sim_lose = torch.sum(pred_norm * lose_norm, dim=-1)

    # gap between chosen and rejected (JEPO Eq. 2)
    delta = sim_win - sim_lose

    # logistic margin, softplus is the stable form of -logsigmoid
    loss = F.softplus(gamma - beta * delta)

    return _apply_reduction(loss, reduction)

# triplet hinge: same goal, but no gradient once the margin is met
# max(0, s_l - s_w + margin)
def triplet_margin_loss(pred_emb, win_emb, lose_emb, margin=0.2, reduction="none"):
    pred_norm = F.normalize(pred_emb, p=2, dim=-1)
    win_norm = F.normalize(win_emb, p=2, dim=-1)
    lose_norm = F.normalize(lose_emb, p=2, dim=-1)

    sim_win = torch.sum(pred_norm * win_norm, dim=-1)
    sim_lose = torch.sum(pred_norm * lose_norm, dim=-1)

    loss = F.relu(sim_lose - sim_win + margin)
    return _apply_reduction(loss, reduction)


# exponential shape: gradient keeps growing on badly ranked pairs
# exp(gamma - beta * (s_w - s_l))
def latent_exp_loss(pred_emb, win_emb, lose_emb, beta=5.0, gamma=1.0, reduction="none"):
    pred_norm = F.normalize(pred_emb, p=2, dim=-1)
    win_norm = F.normalize(win_emb, p=2, dim=-1)
    lose_norm = F.normalize(lose_emb, p=2, dim=-1)

    sim_win = torch.sum(pred_norm * win_norm, dim=-1)
    sim_lose = torch.sum(pred_norm * lose_norm, dim=-1)
    delta = sim_win - sim_lose

    loss = torch.exp(gamma - beta * delta)
    return _apply_reduction(loss, reduction)


# IPO shape: pulls the gap toward a target, so too large a gap is also penalized
# (beta * (s_w - s_l) - gamma)^2
def latent_ipo_loss(pred_emb, win_emb, lose_emb, beta=5.0, gamma=1.0, reduction="none"):
    pred_norm = F.normalize(pred_emb, p=2, dim=-1)
    win_norm = F.normalize(win_emb, p=2, dim=-1)
    lose_norm = F.normalize(lose_emb, p=2, dim=-1)

    sim_win = torch.sum(pred_norm * win_norm, dim=-1)
    sim_lose = torch.sum(pred_norm * lose_norm, dim=-1)
    delta = sim_win - sim_lose

    loss = (beta * delta - gamma) ** 2
    return _apply_reduction(loss, reduction)


# cosine regression: no margin, fit each similarity to a fixed target
# (s_w - t_w)^2 + (s_l - t_l)^2
def latent_cosreg_loss(pred_emb, win_emb, lose_emb, target_win=1.0, target_lose=0.0, reduction="none"):
    pred_norm = F.normalize(pred_emb, p=2, dim=-1)
    win_norm = F.normalize(win_emb, p=2, dim=-1)
    lose_norm = F.normalize(lose_emb, p=2, dim=-1)

    sim_win = torch.sum(pred_norm * win_norm, dim=-1)
    sim_lose = torch.sum(pred_norm * lose_norm, dim=-1)

    loss = (sim_win - target_win) ** 2 + (sim_lose - target_lose) ** 2
    return _apply_reduction(loss, reduction)


# pointwise BCE: no margin, classify each response as good or bad on its own
# -logsigmoid(beta * (s_w - b)) - logsigmoid(-beta * (s_l - b))
def latent_pointbce_loss(pred_emb, win_emb, lose_emb, beta=5.0, boundary=0.5, reduction="none"):
    pred_norm = F.normalize(pred_emb, p=2, dim=-1)
    win_norm = F.normalize(win_emb, p=2, dim=-1)
    lose_norm = F.normalize(lose_emb, p=2, dim=-1)

    sim_win = torch.sum(pred_norm * win_norm, dim=-1)
    sim_lose = torch.sum(pred_norm * lose_norm, dim=-1)

    loss = F.softplus(-beta * (sim_win - boundary)) + F.softplus(beta * (sim_lose - boundary))
    return _apply_reduction(loss, reduction)


# chosen-rejected cosine gap in fp32, since the small tau below amplifies rounding
def _cos_gap(pred_emb, win_emb, lose_emb):
    pred_norm = F.normalize(pred_emb.float(), p=2, dim=-1)
    sim_win = torch.sum(pred_norm * F.normalize(win_emb.float(), p=2, dim=-1), dim=-1)
    sim_lose = torch.sum(pred_norm * F.normalize(lose_emb.float(), p=2, dim=-1), dim=-1)
    return sim_win - sim_lose


# latent DPO (Afzali et al. 2025): improve the gap relative to the frozen SFT model
# gap = s_w - s_l, and gap / tau is the log ratio pi(y_w) / pi(y_l) when pi = softmax(s / tau)
# -logsigmoid(beta * (gap - gap_ref) / tau)
def latent_dpo_loss(pred_emb, win_emb, lose_emb, ref_pred_emb, ref_win_emb, ref_lose_emb,
                    beta=1.0, tau=0.01, reduction="none"):
    delta = _cos_gap(pred_emb, win_emb, lose_emb)
    ref_delta = _cos_gap(ref_pred_emb, ref_win_emb, ref_lose_emb).detach()
    h = (delta - ref_delta) / tau

    loss = F.softplus(-beta * h)
    return _apply_reduction(loss, reduction)


# InfoNCE with the rejected response added as one more negative, no margin
# -log( exp(s_w / t) / (sum_j exp(s_ij / t) + exp(s_l / t)) )
def pref_infonce_loss(pred_emb, win_emb, lose_emb, temperature=0.07, reduction="none"):
    pred_norm = F.normalize(pred_emb.float(), p=2, dim=-1)
    win_norm = F.normalize(win_emb.float(), p=2, dim=-1)
    lose_norm = F.normalize(lose_emb.float(), p=2, dim=-1)
    sim_win = pred_norm @ win_norm.T / temperature                                  # [B, B]
    sim_lose = torch.sum(pred_norm * lose_norm, dim=-1, keepdim=True) / temperature  # [B, 1]
    logits = torch.cat([sim_win, sim_lose], dim=1)
    labels = torch.arange(pred_emb.shape[0], device=pred_emb.device)
    loss = F.cross_entropy(logits, labels, reduction="none")
    return _apply_reduction(loss, reduction)


# JEPO with AlphaPO's reward shape, alpha = 0 is plain JEPO
# r(s) = (1 - exp(-alpha * s)) / alpha
def jepo_alpha_loss(pred_emb, win_emb, lose_emb, beta=5.0, gamma=1.0, alpha=0.0, reduction="none"):
    pred_norm = F.normalize(pred_emb, p=2, dim=-1)
    sim_win = torch.sum(pred_norm * F.normalize(win_emb, p=2, dim=-1), dim=-1)
    sim_lose = torch.sum(pred_norm * F.normalize(lose_emb, p=2, dim=-1), dim=-1)
    if alpha == 0.0:
        r_w, r_l = sim_win, sim_lose
    else:
        r_w = (1.0 - torch.exp(-alpha * sim_win)) / alpha
        r_l = (1.0 - torch.exp(-alpha * sim_lose)) / alpha
    loss = F.softplus(gamma - beta * (r_w - r_l))
    return _apply_reduction(loss, reduction)
