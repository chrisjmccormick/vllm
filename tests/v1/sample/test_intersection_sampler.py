# SPDX-License-Identifier: Apache-2.0

import torch

from vllm.v1.sample.ops.intersection_sampler import (
    intersection_distribution,
    intersection_sample_pairs,
    top_p_probs,
)


def test_intersection_disjoint_falls_back_to_student():
    s_probs = torch.tensor([[0.9, 0.1, 0.0]])
    t_probs = torch.tensor([[0.0, 0.0, 1.0]])
    dist = intersection_distribution(s_probs, t_probs)
    assert torch.allclose(dist, s_probs)


def test_intersection_masks_to_student_support():
    s_probs = torch.tensor([[0.6, 0.4, 0.0]])
    t_probs = torch.tensor([[0.1, 0.2, 0.7]])
    dist = intersection_distribution(s_probs, t_probs)
    assert dist[0, 2].item() == 0.0
    assert abs(dist.sum().item() - 1.0) < 1e-5


def test_intersection_sample_pairs_shape():
    vocab = 32
    s_probs = torch.softmax(torch.randn(4, vocab), dim=-1)
    t_probs = torch.softmax(torch.randn(4, vocab), dim=-1)
    tokens = intersection_sample_pairs(s_probs, t_probs)
    assert tokens.shape == (4,)


def test_top_p_probs_nucleus():
    logits = torch.tensor([[10.0, 1.0, 0.5, 0.1]])
    probs = top_p_probs(logits, top_p=torch.tensor([0.95]), top_k=None)
    assert probs[0, 0] > probs[0, -1]


def test_intersection_extra_discards_teacher_output():
    from vllm.intersection.extra_args import (
        INTERSECTION_DISCARD_OUTPUT,
        intersection_extra_args,
    )

    student = intersection_extra_args(role="student", pair_id=0, think_close_token_id=1)
    teacher = intersection_extra_args(role="teacher", pair_id=0, think_close_token_id=1)
    assert not student[INTERSECTION_DISCARD_OUTPUT]
    assert teacher[INTERSECTION_DISCARD_OUTPUT]
