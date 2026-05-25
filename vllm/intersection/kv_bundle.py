# SPDX-License-Identifier: Apache-2.0
"""Teacher prefix KV bundle — shared contract with guided-rollouts training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class TeacherKVBundle:
    """Post-RoPE K/V tensors for a teacher prompt prefix.

    Per layer, ``layers_k`` and ``layers_v`` are shaped ``(T, H_kv, D)``.
    """

    num_tokens: int
    layers_k: list[torch.Tensor]
    layers_v: list[torch.Tensor]
    num_kv_heads: int
    head_dim: int

    def validate(self) -> None:
        n_layers = len(self.layers_k)
        if n_layers != len(self.layers_v):
            raise ValueError(
                f"layer count mismatch: {n_layers} k vs {len(self.layers_v)} v"
            )
        if n_layers == 0:
            raise ValueError("TeacherKVBundle must have at least one layer")
        for i, (k, v) in enumerate(zip(self.layers_k, self.layers_v)):
            if k.shape != v.shape:
                raise ValueError(f"layer {i}: k shape {k.shape} != v shape {v.shape}")
            if k.shape[0] != self.num_tokens:
                raise ValueError(
                    f"layer {i}: token dim {k.shape[0]} != num_tokens "
                    f"{self.num_tokens}"
                )
            if k.shape[1] != self.num_kv_heads or k.shape[2] != self.head_dim:
                raise ValueError(f"layer {i}: unexpected k shape {k.shape}")

    def to(self, device: torch.device, dtype: torch.dtype | None = None) -> TeacherKVBundle:
        kw: dict[str, Any] = {}
        if dtype is not None:
            kw["dtype"] = dtype
        return TeacherKVBundle(
            num_tokens=self.num_tokens,
            layers_k=[t.to(device, **kw) for t in self.layers_k],
            layers_v=[t.to(device, **kw) for t in self.layers_v],
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
        )


def normalize_teacher_kv_bundle(bundle: Any, device: torch.device) -> TeacherKVBundle:
    """Accept vLLM or guided-rollouts bundles (duck-typed)."""
    if isinstance(bundle, TeacherKVBundle):
        out = bundle.to(device)
    else:
        out = TeacherKVBundle(
            num_tokens=int(bundle.num_tokens),
            layers_k=[t.to(device) for t in bundle.layers_k],
            layers_v=[t.to(device) for t in bundle.layers_v],
            num_kv_heads=int(bundle.num_kv_heads),
            head_dim=int(bundle.head_dim),
        )
    out.validate()
    return out


class TeacherKVRegistry:
    """Worker-side staging for in-process teacher KV injection."""

    def __init__(self) -> None:
        self._registry: dict[int, TeacherKVBundle] = {}

    def register(self, pair_id: int, bundle: Any, device: torch.device) -> None:
        self._registry[pair_id] = normalize_teacher_kv_bundle(bundle, device)

    def get(self, pair_id: int) -> TeacherKVBundle | None:
        return self._registry.get(pair_id)

    def clear(self, pair_id: int | None = None) -> None:
        if pair_id is None:
            self._registry.clear()
        else:
            self._registry.pop(pair_id, None)

    def __bool__(self) -> bool:
        return bool(self._registry)
