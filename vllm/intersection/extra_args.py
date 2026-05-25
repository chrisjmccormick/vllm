# SPDX-License-Identifier: Apache-2.0
"""extra_args keys for teacher-guided intersection sampling."""

from __future__ import annotations

INTERSECTION_ROLE = "intersection_role"
INTERSECTION_PAIR_ID = "intersection_pair_id"
INTERSECTION_DISCARD_OUTPUT = "intersection_discard_output"
THINK_CLOSE_TOKEN_ID = "think_close_token_id"
EXTERNAL_TEACHER_KV_ID = "external_teacher_kv_id"

DEFAULT_THINK_CLOSE_ID = 151649


def intersection_extra_args(
    *,
    role: str,
    pair_id: int,
    think_close_token_id: int = DEFAULT_THINK_CLOSE_ID,
    external_teacher_kv_id: int | None = None,
) -> dict:
    """Build SamplingParams.extra_args for one row of an intersection pair."""
    is_teacher = role == "teacher"
    extra: dict = {
        INTERSECTION_ROLE: role,
        INTERSECTION_PAIR_ID: pair_id,
        THINK_CLOSE_TOKEN_ID: think_close_token_id,
        # Teacher runs internally for logits only; never surface its completion.
        INTERSECTION_DISCARD_OUTPUT: is_teacher,
    }
    if external_teacher_kv_id is not None and is_teacher:
        extra[EXTERNAL_TEACHER_KV_ID] = external_teacher_kv_id
    return extra
