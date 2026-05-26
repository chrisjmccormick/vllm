# SPDX-License-Identifier: Apache-2.0

import torch

from vllm.intersection.extra_args import (
    DEFAULT_INTERSECTION_DISJOINT_MODE,
    INTERSECTION_DISCARD_OUTPUT,
    INTERSECTION_DISJOINT_MODE,
    intersection_extra_args,
    validate_disjoint_mode,
)
from vllm.v1.sample.ops.intersection_sampler import (
    intersection_distribution,
    intersection_sample_pairs,
    is_disjoint,
    top_p_probs,
)


def test_intersection_disjoint_falls_back_to_student():
    s_probs = torch.tensor([[0.9, 0.1, 0.0]])
    t_probs = torch.tensor([[0.0, 0.0, 1.0]])
    dist = intersection_distribution(s_probs, t_probs, disjoint_mode="student")
    assert torch.allclose(dist, s_probs)


def test_intersection_disjoint_student_on_teacher():
    s_probs = torch.tensor([[0.9, 0.1, 0.0]])
    t_probs = torch.tensor([[0.0, 0.0, 1.0]])
    s_full_probs = torch.tensor([[0.5, 0.3, 0.2]])
    dist = intersection_distribution(
        s_probs,
        t_probs,
        disjoint_mode="student_on_teacher",
        s_full_probs=s_full_probs,
    )
    assert abs(dist[0, 2].item() - 1.0) < 1e-5


def test_intersection_disjoint_student_on_teacher_fallback():
    s_probs = torch.tensor([[0.9, 0.1, 0.0]])
    t_probs = torch.tensor([[0.0, 0.0, 1.0]])
    dist = intersection_distribution(
        s_probs, t_probs, disjoint_mode="student_on_teacher"
    )
    assert torch.allclose(dist, s_probs)


def test_intersection_disjoint_student_on_teacher_uses_intersection_when_not_disjoint():
    s_probs = torch.tensor([[0.0, 0.2, 0.8]])
    t_probs = torch.tensor([[0.5, 0.5, 0.0]])
    s_full_probs = torch.tensor([[0.1, 0.1, 0.8]])
    dist = intersection_distribution(
        s_probs,
        t_probs,
        disjoint_mode="student_on_teacher",
        s_full_probs=s_full_probs,
    )
    assert abs(dist[0, 1].item() - 1.0) < 1e-5


def test_intersection_disjoint_teacher_force_top():
    s_probs = torch.tensor([[0.9, 0.1, 0.0]])
    t_probs = torch.tensor([[0.2, 0.3, 0.5]])
    dist = intersection_distribution(
        s_probs, t_probs, disjoint_mode="teacher_force_top"
    )
    assert dist[0].tolist() == [0.0, 0.0, 1.0]


def test_intersection_masks_to_student_support():
    s_probs = torch.tensor([[0.6, 0.4, 0.0]])
    t_probs = torch.tensor([[0.1, 0.2, 0.7]])
    dist = intersection_distribution(s_probs, t_probs)
    assert dist[0, 2].item() == 0.0
    assert abs(dist.sum().item() - 1.0) < 1e-5


def test_is_disjoint():
    s_probs = torch.tensor([[0.6, 0.4, 0.0], [0.5, 0.5, 0.0]])
    t_probs = torch.tensor([[0.1, 0.2, 0.7], [0.25, 0.25, 0.5]])
    mask = is_disjoint(s_probs, t_probs)
    assert mask.tolist() == [True, False]


def test_intersection_sample_pairs_shape():
    vocab = 32
    s_probs = torch.softmax(torch.randn(4, vocab), dim=-1)
    t_probs = torch.softmax(torch.randn(4, vocab), dim=-1)
    tokens, disjoint = intersection_sample_pairs(s_probs, t_probs)
    assert tokens.shape == (4,)
    assert disjoint.shape == (4,)


def test_top_p_probs_nucleus():
    logits = torch.tensor([[10.0, 1.0, 0.5, 0.1]])
    probs = top_p_probs(logits, top_p=torch.tensor([0.95]), top_k=None)
    assert probs[0, 0] > probs[0, -1]


def test_intersection_extra_discards_teacher_output():
    student = intersection_extra_args(role="student", pair_id=0, think_close_token_id=1)
    teacher = intersection_extra_args(role="teacher", pair_id=0, think_close_token_id=1)
    assert not student[INTERSECTION_DISCARD_OUTPUT]
    assert teacher[INTERSECTION_DISCARD_OUTPUT]


def test_intersection_extra_disjoint_mode_default():
    student = intersection_extra_args(role="student", pair_id=0, think_close_token_id=1)
    assert student[INTERSECTION_DISJOINT_MODE] == DEFAULT_INTERSECTION_DISJOINT_MODE


def test_validate_disjoint_mode_rejects_unknown():
    try:
        validate_disjoint_mode("bogus")
    except ValueError as exc:
        assert "bogus" in str(exc)
    else:
        raise AssertionError("expected ValueError")
