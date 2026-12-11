import torch
import torch.nn.functional as F

def _apply_reduction(loss: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "none":
        return loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    raise ValueError(f"Unsupported reduction: {reduction}")

def infonce_loss(pred_embeddings, target_embeddings, temperature=0.07,
                 reduction="mean", gather_distributed=False,
                 bidirectional=False):
    """InfoNCE over [B, Dim] pairs, positive on the diagonal; pretraining and the JEPO anchor (paper Eq. 5)."""
    pred_norm = F.normalize(pred_embeddings, p=2, dim=-1)
    target_norm = F.normalize(target_embeddings, p=2, dim=-1)

    local_bs = pred_norm.shape[0]

    # gather_distributed: negatives from all DDP ranks (assumes equal per-rank batch).
    # bidirectional: symmetric pred->target + target->pred, as in VL-JEPA §2 pretraining.
    use_gather = (
        gather_distributed
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )

    if use_gather:
        from torch.distributed.nn.functional import all_gather as _ag
        rank = torch.distributed.get_rank()
        # autograd-aware all_gather: backward reduce-scatters grads to shards.
        all_target = torch.cat(_ag(target_norm), dim=0)  # [world*B, Dim]
        # positive for local row i is global index rank*B + i
        labels = torch.arange(local_bs, device=pred_norm.device) + rank * local_bs
        logits_p2t = torch.matmul(pred_norm, all_target.T) / temperature  # [B, W*B]
        loss = F.cross_entropy(logits_p2t, labels, reduction="none")
        if bidirectional:
            all_pred = torch.cat(_ag(pred_norm), dim=0)  # [world*B, Dim]
            logits_t2p = torch.matmul(target_norm, all_pred.T) / temperature
            loss_t2p = F.cross_entropy(logits_t2p, labels, reduction="none")
            loss = 0.5 * (loss + loss_t2p)
    else:
        # in-batch [B, B], positive is the diagonal.
        logits = torch.matmul(pred_norm, target_norm.T) / temperature
        labels = torch.arange(local_bs, device=pred_norm.device)
        loss = F.cross_entropy(logits, labels, reduction="none")
        if bidirectional:
            loss_t2p = F.cross_entropy(logits.T, labels, reduction="none")
            loss = 0.5 * (loss + loss_t2p)

    return _apply_reduction(loss, reduction)


def jepo_loss(pred_emb, win_emb, lose_emb, beta=5.0, gamma=1.0, reduction="none"):
    """JEPO (paper Eq. 4): -logsigmoid(beta * (s_w - s_l) - gamma)."""
    pred_norm = F.normalize(pred_emb, p=2, dim=-1)
    win_norm = F.normalize(win_emb, p=2, dim=-1)
    lose_norm = F.normalize(lose_emb, p=2, dim=-1)

    # cosine ranking score (paper Eq. 1)
    sim_win = torch.sum(pred_norm * win_norm, dim=-1)
    sim_lose = torch.sum(pred_norm * lose_norm, dim=-1)
    # chosen-rejected gap the margin acts on (paper Eq. 2)
    delta = sim_win - sim_lose
    loss = F.softplus(gamma - beta * delta)

    return _apply_reduction(loss, reduction)

def triplet_margin_loss(pred_emb, win_emb, lose_emb, margin=0.2, reduction="none"):
    """Triplet hinge baseline: max(0, s_l - s_w + margin)."""
    pred_norm = F.normalize(pred_emb, p=2, dim=-1)
    win_norm = F.normalize(win_emb, p=2, dim=-1)
    lose_norm = F.normalize(lose_emb, p=2, dim=-1)

    sim_win = torch.sum(pred_norm * win_norm, dim=-1)
    sim_lose = torch.sum(pred_norm * lose_norm, dim=-1)

    loss = F.relu(sim_lose - sim_win + margin)
    return _apply_reduction(loss, reduction)


def latent_exp_loss(pred_emb, win_emb, lose_emb, beta=5.0, gamma=1.0, reduction="none"):
    """Exponential loss-shape ablation (unbounded gradient): exp(gamma - beta * (s_w - s_l))."""

    pred_norm = F.normalize(pred_emb, p=2, dim=-1)
    win_norm = F.normalize(win_emb, p=2, dim=-1)
    lose_norm = F.normalize(lose_emb, p=2, dim=-1)

    sim_win = torch.sum(pred_norm * win_norm, dim=-1)
    sim_lose = torch.sum(pred_norm * lose_norm, dim=-1)
    delta = sim_win - sim_lose

    loss = torch.exp(gamma - beta * delta)
    return _apply_reduction(loss, reduction)


def latent_ipo_loss(pred_emb, win_emb, lose_emb, beta=5.0, gamma=1.0, reduction="none"):
    """IPO-style non-monotone loss-shape ablation: (beta * (s_w - s_l) - gamma)^2."""

    pred_norm = F.normalize(pred_emb, p=2, dim=-1)
    win_norm = F.normalize(win_emb, p=2, dim=-1)
    lose_norm = F.normalize(lose_emb, p=2, dim=-1)

    sim_win = torch.sum(pred_norm * win_norm, dim=-1)
    sim_lose = torch.sum(pred_norm * lose_norm, dim=-1)
    delta = sim_win - sim_lose

    loss = (beta * delta - gamma) ** 2
    return _apply_reduction(loss, reduction)


def latent_cosreg_loss(pred_emb, win_emb, lose_emb, target_win=1.0, target_lose=0.0, reduction="none"):
    """Margin-free cosine regression (collapse-prone without the anchor): (s_w - t_w)^2 + (s_l - t_l)^2."""

    pred_norm = F.normalize(pred_emb, p=2, dim=-1)
    win_norm = F.normalize(win_emb, p=2, dim=-1)
    lose_norm = F.normalize(lose_emb, p=2, dim=-1)

    sim_win = torch.sum(pred_norm * win_norm, dim=-1)
    sim_lose = torch.sum(pred_norm * lose_norm, dim=-1)

    loss = (sim_win - target_win) ** 2 + (sim_lose - target_lose) ** 2
    return _apply_reduction(loss, reduction)


def latent_pointbce_loss(pred_emb, win_emb, lose_emb, beta=5.0, boundary=0.5, reduction="none"):
    """Margin-free pointwise BCE: -logsigmoid(beta*(s_w - b)) - logsigmoid(-beta*(s_l - b))."""

    pred_norm = F.normalize(pred_emb, p=2, dim=-1)
    win_norm = F.normalize(win_emb, p=2, dim=-1)
    lose_norm = F.normalize(lose_emb, p=2, dim=-1)

    sim_win = torch.sum(pred_norm * win_norm, dim=-1)
    sim_lose = torch.sum(pred_norm * lose_norm, dim=-1)

    loss = F.softplus(-beta * (sim_win - boundary)) + F.softplus(beta * (sim_lose - boundary))
    return _apply_reduction(loss, reduction)


def _cos_gap(pred_emb, win_emb, lose_emb):
    # fp32: dividing by tau ~ 0.01 would amplify bf16 rounding
    pred_norm = F.normalize(pred_emb.float(), p=2, dim=-1)
    sim_win = torch.sum(pred_norm * F.normalize(win_emb.float(), p=2, dim=-1), dim=-1)
    sim_lose = torch.sum(pred_norm * F.normalize(lose_emb.float(), p=2, dim=-1), dim=-1)
    return sim_win - sim_lose


def latent_dpo_loss(pred_emb, win_emb, lose_emb, ref_pred_emb, ref_win_emb, ref_lose_emb,
                    beta=1.0, tau=0.01, reduction="none"):
    """Latent DPO (Afzali et al. 2025): -logsigmoid(beta * [(s_w - s_l) - (s_w_ref - s_l_ref)] / tau), ref = frozen SFT."""

    delta = _cos_gap(pred_emb, win_emb, lose_emb)
    ref_delta = _cos_gap(ref_pred_emb, ref_win_emb, ref_lose_emb).detach()
    h = (delta - ref_delta) / tau

    loss = F.softplus(-beta * h)
    return _apply_reduction(loss, reduction)


def ref_kl_loss(pred_emb, cand_emb, ref_pred_emb, ref_cand_emb, tau=0.01, reduction="none"):
    """KL(pi || pi_ref), pi = softmax of s(x, y)/tau over M in-batch candidates; preds [N, Dim], cands [M, Dim]."""

    logits = (F.normalize(pred_emb.float(), p=2, dim=-1)
              @ F.normalize(cand_emb.float(), p=2, dim=-1).T / tau)
    ref_logits = (F.normalize(ref_pred_emb.float(), p=2, dim=-1)
                  @ F.normalize(ref_cand_emb.float(), p=2, dim=-1).T / tau).detach()
    logp = F.log_softmax(logits, dim=-1)
    ref_logp = F.log_softmax(ref_logits, dim=-1)

    loss = torch.sum(logp.exp() * (logp - ref_logp), dim=-1)
    return _apply_reduction(loss, reduction)


def pref_infonce_loss(pred_emb, win_emb, lose_emb, temperature=0.07, reduction="none"):
    """InfoNCE with each row's own rejected response added as a hard negative (no margin)."""
    pred_norm = F.normalize(pred_emb.float(), p=2, dim=-1)
    win_norm = F.normalize(win_emb.float(), p=2, dim=-1)
    lose_norm = F.normalize(lose_emb.float(), p=2, dim=-1)
    sim_win = pred_norm @ win_norm.T / temperature                                  # [B, B]
    sim_lose = torch.sum(pred_norm * lose_norm, dim=-1, keepdim=True) / temperature  # [B, 1]
    logits = torch.cat([sim_win, sim_lose], dim=1)
    labels = torch.arange(pred_emb.shape[0], device=pred_emb.device)
    loss = F.cross_entropy(logits, labels, reduction="none")
    return _apply_reduction(loss, reduction)


def jepo_alpha_loss(pred_emb, win_emb, lose_emb, beta=5.0, gamma=1.0, alpha=0.0, reduction="none"):
    """AlphaPO-shaped JEPO: reward r(s) = (1 - exp(-alpha*s))/alpha, alpha = 0 is JEPO."""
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
