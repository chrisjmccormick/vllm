# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm.intersection.extra_args import (
    EXTERNAL_TEACHER_KV_ID,
    intersection_extra_args,
)
from vllm.intersection.kv_bundle import TeacherKVBundle, TeacherKVRegistry
from vllm.intersection.kv_inject import build_prefix_slot_mapping, inject_teacher_kv_bundle


def test_intersection_extra_args_external_kv_teacher_only():
    teacher = intersection_extra_args(
        role="teacher", pair_id=3, external_teacher_kv_id=0
    )
    assert teacher[EXTERNAL_TEACHER_KV_ID] == 0

    student = intersection_extra_args(
        role="student", pair_id=3, external_teacher_kv_id=0
    )
    assert EXTERNAL_TEACHER_KV_ID not in student


def test_build_prefix_slot_mapping():
    # block_size=4, blocks [10, 11] -> slots 40..47
    mapping = build_prefix_slot_mapping([10, 11], block_size=4, num_tokens=6)
    assert mapping.tolist() == [40, 41, 42, 43, 44, 45]


def test_teacher_kv_bundle_validate():
    k = torch.zeros(8, 2, 4)
    v = torch.zeros(8, 2, 4)
    bundle = TeacherKVBundle(
        num_tokens=8,
        layers_k=[k, k.clone()],
        layers_v=[v, v.clone()],
        num_kv_heads=2,
        head_dim=4,
    )
    bundle.validate()


def test_teacher_kv_registry():
    reg = TeacherKVRegistry()
    k = torch.zeros(4, 2, 4)
    v = torch.zeros(4, 2, 4)
    bundle = TeacherKVBundle(
        num_tokens=4,
        layers_k=[k],
        layers_v=[v],
        num_kv_heads=2,
        head_dim=4,
    )
    reg.register(0, bundle, torch.device("cpu"))
    assert reg.get(0) is not None
    reg.clear(0)
    assert reg.get(0) is None


def test_inject_teacher_kv_roundtrip_flash_layout():
    block_size = 4
    num_blocks = 3
    num_kv_heads = 2
    head_dim = 4
    num_tokens = 10

    # FlashAttention paged layout: (2, num_blocks, block_size, H, D)
    kv_cache = torch.zeros(2, num_blocks, block_size, num_kv_heads, head_dim)
    block_ids = [1, 2]
    slot_mapping = build_prefix_slot_mapping(block_ids, block_size, num_tokens)

    layers_k = [torch.randn(num_tokens, num_kv_heads, head_dim)]
    layers_v = [torch.randn(num_tokens, num_kv_heads, head_dim)]
    bundle = TeacherKVBundle(
        num_tokens=num_tokens,
        layers_k=layers_k,
        layers_v=layers_v,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )

    class DummyLayer:
        pass

    layer = DummyLayer()
    layer.kv_cache = kv_cache

    inject_teacher_kv_bundle(
        bundle,
        layer_names=["layer0"],
        static_forward_context={"layer0": layer},
        slot_mapping=slot_mapping,
        attn_metadata=None,
        block_size=block_size,
    )

    flat = kv_cache.reshape(2, num_blocks * block_size, num_kv_heads, head_dim)
    expected = torch.stack([layers_k[0], layers_v[0]], dim=0)
    assert torch.allclose(flat[:, slot_mapping], expected)
