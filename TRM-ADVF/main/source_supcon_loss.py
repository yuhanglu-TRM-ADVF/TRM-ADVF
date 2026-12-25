# -*- coding: utf-8 -*-
import torch
import torch.nn.functional as F


def _zero_loss_with_stats(source_embeddings, batch_size):
    stats = {
        "batch_size": int(batch_size),
        "valid_anchors": 0,
        "positive_pairs": 0,
        "positive_anchor_ratio": 0.0,
        "same_label_cosine": 0.0,
        "diff_label_cosine": 0.0,
    }
    return source_embeddings.sum() * 0.0, stats


def source_supervised_contrastive_loss(source_embeddings, labels, projector, temperature=0.1, return_stats=False):
    """Supervised contrastive loss on source-level event representations.

    Only uses ground-truth rumor labels. Anchors without same-label positives in
    the mini-batch are ignored, so the loss is safe under imbalanced batches.
    """
    labels = labels.view(-1)
    if source_embeddings.size(0) <= 1:
        loss, stats = _zero_loss_with_stats(source_embeddings, source_embeddings.size(0))
        return (loss, stats) if return_stats else loss

    z = F.normalize(projector(source_embeddings), p=2, dim=-1)
    logits = torch.matmul(z, z.transpose(0, 1)) / max(float(temperature), 1e-6)
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()

    batch_size = labels.size(0)
    self_mask = torch.eye(batch_size, dtype=torch.bool, device=labels.device)
    positive_mask = labels.unsqueeze(0).eq(labels.unsqueeze(1)) & (~self_mask)
    valid_anchor = positive_mask.any(dim=1)
    if not valid_anchor.any():
        loss, stats = _zero_loss_with_stats(source_embeddings, batch_size)
        return (loss, stats) if return_stats else loss

    exp_logits = torch.exp(logits) * (~self_mask).float()
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    positive_count = positive_mask.sum(dim=1).clamp_min(1)
    mean_log_prob_pos = (positive_mask.float() * log_prob).sum(dim=1) / positive_count
    loss = -mean_log_prob_pos[valid_anchor].mean()

    with torch.no_grad():
        cosine = torch.matmul(z, z.transpose(0, 1))
        positive_values = cosine[positive_mask]
        negative_mask = labels.unsqueeze(0).ne(labels.unsqueeze(1)) & (~self_mask)
        negative_values = cosine[negative_mask]
        stats = {
            "batch_size": int(batch_size),
            "valid_anchors": int(valid_anchor.sum().detach().cpu()),
            "positive_pairs": int(positive_mask.sum().detach().cpu()),
            "positive_anchor_ratio": float(valid_anchor.float().mean().detach().cpu()),
            "same_label_cosine": float(positive_values.mean().detach().cpu()) if positive_values.numel() > 0 else 0.0,
            "diff_label_cosine": float(negative_values.mean().detach().cpu()) if negative_values.numel() > 0 else 0.0,
        }
    return (loss, stats) if return_stats else loss
