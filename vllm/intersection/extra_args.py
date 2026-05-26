# SPDX-License-Identifier: Apache-2.0
"""extra_args keys for teacher-guided intersection sampling."""

from __future__ import annotations

INTERSECTION_ROLE = "intersection_role"
INTERSECTION_PAIR_ID = "intersection_pair_id"
INTERSECTION_DISCARD_OUTPUT = "intersection_discard_output"
INTERSECTION_DISJOINT_MODE = "intersection_disjoint_mode"
THINK_CLOSE_TOKEN_ID = "think_close_token_id"
EXTERNAL_TEACHER_KV_ID = "external_teacher_kv_id"

DEFAULT_THINK_CLOSE_ID = 151649
DEFAULT_INTERSECTION_DISJOINT_MODE = "student"

VALID_INTERSECTION_DISJOINT_MODES = frozenset(
    {
        "student",
        "student_on_teacher",
        "teacher_force_top",
        "teacher_force_sample",
    }
)


def validate_disjoint_mode(mode: str) -> str:
    if mode not in VALID_INTERSECTION_DISJOINT_MODES:
        raise ValueError(
            f"Invalid {INTERSECTION_DISJOINT_MODE}={mode!r}; "
            f"expected one of {sorted(VALID_INTERSECTION_DISJOINT_MODES)}"
        )
    return mode


def intersection_extra_args(
    *,
    role: str,
    pair_id: int,
    think_close_token_id: int = DEFAULT_THINK_CLOSE_ID,
    external_teacher_kv_id: int | None = None,
    disjoint_mode: str = DEFAULT_INTERSECTION_DISJOINT_MODE,
) -> dict:
    """Build SamplingParams.extra_args for one row of an intersection pair."""
    is_teacher = role == "teacher"
    extra: dict = {
        INTERSECTION_ROLE: role,
        INTERSECTION_PAIR_ID: pair_id,
        THINK_CLOSE_TOKEN_ID: think_close_token_id,
        INTERSECTION_DISJOINT_MODE: validate_disjoint_mode(disjoint_mode),
        # Teacher runs internally for logits only; never surface its completion.
        INTERSECTION_DISCARD_OUTPUT: is_teacher,
    }
    if external_teacher_kv_id is not None and is_teacher:
        extra[EXTERNAL_TEACHER_KV_ID] = external_teacher_kv_id
    return extra
