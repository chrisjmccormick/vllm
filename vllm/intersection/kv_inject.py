# SPDX-License-Identifier: Apache-2.0
"""Inject dense teacher prefix KV into vLLM paged cache buffers."""

from __future__ import annotations

from typing import Any

import torch

from vllm.intersection.kv_bundle import TeacherKVBundle
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata

logger = init_logger(__name__)


def build_prefix_slot_mapping(
    block_ids: list[int],
    block_size: int,
    num_tokens: int,
) -> torch.Tensor:
    """Map prefix token positions to physical paged-KV slot indices."""
    if num_tokens <= 0:
        return torch.empty(0, dtype=torch.int64)
    block_ids_tensor = torch.tensor(block_ids, dtype=torch.int64)
    num_blocks = block_ids_tensor.shape[0]
    block_offsets = torch.arange(0, block_size, dtype=torch.int64)
    slot_mapping = (
        block_offsets.reshape((1, block_size))
        + block_ids_tensor.reshape((num_blocks, 1)) * block_size
    )
    return slot_mapping.flatten()[:num_tokens]


def _inject_kv_into_layer(
    dst_kv_cache_layer: torch.Tensor,
    src_kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    attn_metadata: AttentionMetadata | None,
    block_size: int,
) -> None:
    """Scatter ``src_kv_cache`` (2, T, ...) into paged ``dst_kv_cache_layer``."""
    if slot_mapping.numel() == 0:
        return

    dst_kv_cache_layer_shape = dst_kv_cache_layer.shape
    if isinstance(attn_metadata, MLACommonMetadata):
        num_pages = dst_kv_cache_layer_shape[0]
        page_size = dst_kv_cache_layer_shape[1]
        flat = dst_kv_cache_layer.reshape(num_pages * page_size, -1)
        flat[slot_mapping, ...] = src_kv_cache
    elif isinstance(attn_metadata, TritonAttentionMetadata):
        block_idxs = slot_mapping // block_size
        offsets = slot_mapping % block_size
        dst_kv_cache_layer[block_idxs, :, offsets] = src_kv_cache
    else:
        num_pages = dst_kv_cache_layer_shape[1]
        page_size = dst_kv_cache_layer_shape[2]
        flat = dst_kv_cache_layer.reshape(2, num_pages * page_size, -1)
        if src_kv_cache.dim() == 4:
            # Bundle layout (2, T, H_kv, D) -> paged layout (2, T, H_kv * D).
            src_kv_cache = src_kv_cache.reshape(
                src_kv_cache.shape[0], src_kv_cache.shape[1], -1
            )
        flat[:, slot_mapping, ...] = src_kv_cache


def inject_teacher_kv_bundle(
    bundle: TeacherKVBundle,
    *,
    layer_names: list[str],
    static_forward_context: dict[str, Any],
    slot_mapping: torch.Tensor,
    attn_metadata: AttentionMetadata | dict[str, AttentionMetadata] | None,
    block_size: int,
) -> None:
    """Write all layers of a teacher bundle into bound ``layer.kv_cache`` tensors."""
    bundle.validate()
    if len(layer_names) != len(bundle.layers_k):
        raise ValueError(
            f"layer count mismatch: model has {len(layer_names)} attention layers, "
            f"bundle has {len(bundle.layers_k)}"
        )

    first_layer = static_forward_context.get(layer_names[0])
    device = getattr(first_layer, "kv_cache", None)
    if device is not None:
        device = device.device
    slot_mapping = slot_mapping.to(device=device)

    for layer_idx, layer_name in enumerate(layer_names):
        layer = static_forward_context.get(layer_name)
        if layer is None:
            continue
        kv_cache_layer = getattr(layer, "kv_cache", None)
        if kv_cache_layer is None:
            continue

        k = bundle.layers_k[layer_idx]
        v = bundle.layers_v[layer_idx]
        src = torch.stack([k, v], dim=0).contiguous()

        layer_attn_metadata: AttentionMetadata | None
        if isinstance(attn_metadata, dict):
            layer_attn_metadata = attn_metadata.get(layer_name)
        else:
            layer_attn_metadata = attn_metadata

        _inject_kv_into_layer(
            kv_cache_layer,
            src,
            slot_mapping,
            layer_attn_metadata,
            block_size,
        )
