# SPDX-License-Identifier: Apache-2.0
"""Intersection sampling: teacher mass restricted to student top-p nucleus."""

from __future__ import annotations

from typing import Literal

import torch

MIN_TOKENS_TO_KEEP = 1

DisjointMode = Literal[
    "student",
    "student_on_teacher",
    "teacher_force_top",
    "teacher_force_sample",
]

_DISJOINT_EPS = 1e-9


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


def is_disjoint(s_probs: torch.Tensor, t_probs: torch.Tensor) -> torch.Tensor:
    """Return (N,) bool: student and teacher top-p supports do not overlap."""
    masked = torch.where(s_probs > 0, t_probs, torch.zeros_like(t_probs))
    return masked.sum(dim=-1) < _DISJOINT_EPS


def _student_on_teacher_distribution(
    s_probs: torch.Tensor,
    t_probs: torch.Tensor,
    *,
    s_full_probs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Renormalize student mass over the teacher nucleus.

    Uses ``s_full_probs`` (pre-top-p student softmax) when provided so disjoint
    steps can still rank tokens in the teacher nucleus that fell outside the
    student's top-p support. Falls back to ``s_probs`` when no teacher token
    has positive mass.
    """
    source = s_full_probs if s_full_probs is not None else s_probs
    alt = torch.where(t_probs > 0, source, torch.zeros_like(source))
    alt_tot = alt.sum(dim=-1, keepdim=True)
    has_support = alt_tot >= _DISJOINT_EPS
    fallback = s_probs
    return torch.where(
        has_support,
        alt / alt_tot.clamp(min=_DISJOINT_EPS),
        fallback,
    )


def _teacher_top_distribution(t_probs: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(t_probs)
    out.scatter_(1, t_probs.argmax(dim=-1, keepdim=True), 1.0)
    return out


def _teacher_sample_distribution(t_probs: torch.Tensor) -> torch.Tensor:
    return t_probs / t_probs.sum(dim=-1, keepdim=True).clamp(min=_DISJOINT_EPS)


def intersection_distribution(
    s_probs: torch.Tensor,
    t_probs: torch.Tensor,
    *,
    disjoint_mode: DisjointMode = "student",
    s_full_probs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Intersection sample distribution with configurable disjoint handling."""
    masked = torch.where(s_probs > 0, t_probs, torch.zeros_like(t_probs))
    totals = masked.sum(dim=-1, keepdim=True)
    disjoint = totals.squeeze(-1) < _DISJOINT_EPS
    intersect = masked / totals.clamp(min=_DISJOINT_EPS)

    if disjoint_mode == "student":
        disjoint_dist = s_probs
    elif disjoint_mode == "student_on_teacher":
        disjoint_dist = _student_on_teacher_distribution(
            s_probs, t_probs, s_full_probs=s_full_probs
        )
    elif disjoint_mode == "teacher_force_top":
        disjoint_dist = _teacher_top_distribution(t_probs)
    elif disjoint_mode == "teacher_force_sample":
        disjoint_dist = _teacher_sample_distribution(t_probs)
    else:
        raise ValueError(f"Unknown disjoint_mode: {disjoint_mode!r}")

    return torch.where(disjoint.unsqueeze(-1), disjoint_dist, intersect)


def gumbel_sample(probs: torch.Tensor) -> torch.Tensor:
    """Gumbel-max sample without CPU sync (matches vLLM random_sample)."""
    q = torch.empty_like(probs)
    q.exponential_()
    return probs.div(q).argmax(dim=-1).view(-1)


def intersection_sample_pairs(
    s_probs: torch.Tensor,
    t_probs: torch.Tensor,
    *,
    disjoint_mode: DisjointMode = "student",
    s_full_probs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample one token per pair. Returns (tokens, disjoint_mask)."""
    disjoint = is_disjoint(s_probs, t_probs)
    dist = intersection_distribution(
        s_probs,
        t_probs,
        disjoint_mode=disjoint_mode,
        s_full_probs=s_full_probs,
    )
    return gumbel_sample(dist), disjoint
