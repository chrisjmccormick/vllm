# SPDX-License-Identifier: Apache-2.0
"""Intersection sampling: teacher mass restricted to student top-p nucleus."""

from __future__ import annotations

import torch

MIN_TOKENS_TO_KEEP = 1


def top_p_probs(
    logits: torch.Tensor,
    top_p: torch.Tensor | None,
    top_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Top-k / top-p filter then softmax. Returns (B, V) probabilities."""
    scores = logits.clone()
    if top_k is not None:
        no_top_k = top_k == scores.shape[1]
        k = top_k.masked_fill(no_top_k, 1)
        max_top_k = int(k.max().item()) if k.numel() else 0
        if max_top_k > 0:
            top_k_mask = scores.topk(max_top_k, dim=1).values.gather(
                1, (k - 1).unsqueeze(1).long()
            )
            top_k_mask = top_k_mask.masked_fill(no_top_k.unsqueeze(1), float("-inf"))
            scores = scores.masked_fill(scores < top_k_mask, float("-inf"))

    if top_p is not None:
        sorted_logits, sorted_idx = torch.sort(scores, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        sorted_remove = (cumulative - sorted_probs) > top_p.unsqueeze(dim=1)
        sorted_remove[..., :MIN_TOKENS_TO_KEEP] = False
        remove = torch.zeros_like(scores, dtype=torch.bool)
        remove.scatter_(dim=-1, index=sorted_idx, src=sorted_remove)
        scores = scores.masked_fill(remove, float("-inf"))

    return torch.softmax(scores, dim=-1, dtype=torch.float32)


def intersection_distribution(
    s_probs: torch.Tensor,
    t_probs: torch.Tensor,
) -> torch.Tensor:
    """Restrict teacher to student nucleus, renormalize; fall back to student."""
    masked = torch.where(s_probs > 0, t_probs, torch.zeros_like(t_probs))
    totals = masked.sum(dim=-1, keepdim=True)
    fallback = totals.squeeze(-1) < 1e-9
    out = torch.where(fallback.unsqueeze(-1), s_probs, masked / totals.clamp(min=1e-9))
    return out


def gumbel_sample(probs: torch.Tensor) -> torch.Tensor:
    """Gumbel-max sample without CPU sync (matches vLLM random_sample)."""
    q = torch.empty_like(probs)
    q.exponential_()
    return probs.div(q).argmax(dim=-1).view(-1)


def intersection_sample_pairs(
    s_probs: torch.Tensor,
    t_probs: torch.Tensor,
) -> torch.Tensor:
    """Sample one token per pair. s_probs/t_probs: (N, V). Returns (N,) int64."""
    dist = intersection_distribution(s_probs, t_probs)
    return gumbel_sample(dist)
