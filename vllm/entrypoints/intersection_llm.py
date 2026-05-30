# SPDX-License-Identifier: Apache-2.0
"""Teacher-guided intersection sampling via paired vLLM requests."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from tqdm.auto import tqdm

from vllm.entrypoints.llm import LLM
from vllm.inputs import TokensPrompt
from vllm.intersection.extra_args import (
    DEFAULT_INTERSECTION_DISJOINT_MODE,
    DEFAULT_THINK_CLOSE_ID,
    intersection_extra_args,
    validate_disjoint_mode,
)
from vllm.outputs import RequestOutput
from vllm.sampling_params import SamplingParams


def generate_intersection(
    llm: LLM,
    pairs: Sequence[tuple[list[int], list[int]]],
    sampling_params: SamplingParams,
    *,
    think_close_token_id: int = DEFAULT_THINK_CLOSE_ID,
    external_teacher_kv_ids: Sequence[int | None] | None = None,
    per_pair_max_tokens: Sequence[int] | None = None,
    disjoint_mode: str = DEFAULT_INTERSECTION_DISJOINT_MODE,
    use_tqdm: bool | Callable[..., tqdm] = True,
) -> list[RequestOutput]:
    """Run teacher-guided intersection sampling for pre-tokenized prompt pairs.

    Each pair is (student_token_ids, teacher_token_ids). Submits 2 requests
    per pair internally; returns **student completions only** — teacher
    sequences are never included in the result (option 2: drop teacher output).

    Teacher prompts must be pre-built upstream.

    ``external_teacher_kv_ids`` parallels ``pairs``: when entry ``i`` is an
    int, the teacher row for pair ``i`` loads prefix KV from
    ``llm.register_teacher_kv(external_teacher_kv_ids[i], bundle)`` after
    prefill (post-prefill overwrite).

    ``per_pair_max_tokens`` parallels ``pairs``: when provided, overrides
    ``sampling_params.max_tokens`` per pair on both student and teacher rows.
    Use this for per-problem generation budgets without rebuilding the base
    ``SamplingParams`` between calls.

    ``disjoint_mode`` controls inside-think steps where student and teacher
    top-p nuclei do not overlap:

    - ``student`` (default): sample from the student nucleus (legacy behavior)
    - ``student_on_teacher``: sample from student mass renormalized over the
      teacher nucleus (on-policy among teacher-feasible tokens)
    - ``teacher_force_top``: take the teacher nucleus argmax (off-policy rescue)
    - ``teacher_force_sample``: sample from the teacher nucleus

    Finished student ``RequestOutput`` objects include ``intersection_n_disjoint``:
    the count of inside-think steps where nuclei were disjoint.
    """
    if not pairs:
        return []

    if external_teacher_kv_ids is not None and len(external_teacher_kv_ids) != len(
        pairs
    ):
        raise ValueError(
            "external_teacher_kv_ids must have the same length as pairs "
            f"({len(external_teacher_kv_ids)} vs {len(pairs)})"
        )
    if per_pair_max_tokens is not None and len(per_pair_max_tokens) != len(pairs):
        raise ValueError(
            "per_pair_max_tokens must have the same length as pairs "
            f"({len(per_pair_max_tokens)} vs {len(pairs)})"
        )

    disjoint_mode = validate_disjoint_mode(disjoint_mode)
    prompts: list[TokensPrompt] = []
    params: list[SamplingParams] = []
    n_pairs = len(pairs)

    for pair_id, (s_ids, t_ids) in enumerate(pairs):
        external_kv_id = (
            None
            if external_teacher_kv_ids is None
            else external_teacher_kv_ids[pair_id]
        )
        sp = sampling_params.clone()
        sp.extra_args = {
            **(sp.extra_args or {}),
            **intersection_extra_args(
                role="student",
                pair_id=pair_id,
                think_close_token_id=think_close_token_id,
                disjoint_mode=disjoint_mode,
            ),
        }
        tp = sampling_params.clone()
        tp.extra_args = {
            **(tp.extra_args or {}),
            **intersection_extra_args(
                role="teacher",
                pair_id=pair_id,
                think_close_token_id=think_close_token_id,
                external_teacher_kv_id=external_kv_id,
                disjoint_mode=disjoint_mode,
            ),
        }
        if per_pair_max_tokens is not None:
            sp.max_tokens = int(per_pair_max_tokens[pair_id])
            tp.max_tokens = int(per_pair_max_tokens[pair_id])
        prompts.append(TokensPrompt(prompt_token_ids=list(s_ids)))
        params.append(sp)
        prompts.append(TokensPrompt(prompt_token_ids=list(t_ids)))
        params.append(tp)

    # Teacher requests set intersection_discard_output; engine returns students only.
    # Disable inner tqdm (it counts both rows); optional outer bar tracks pairs.
    bar = None
    if use_tqdm is True:
        bar = tqdm(total=n_pairs, desc="Intersection rollouts")
    elif callable(use_tqdm):
        bar = use_tqdm(total=n_pairs, desc="Intersection rollouts")
    all_outputs = llm.generate(prompts, params, use_tqdm=False)
    if len(all_outputs) != n_pairs:
        raise RuntimeError(
            f"Expected {n_pairs} student outputs, got {len(all_outputs)} "
            "(teacher rows should be discarded by the engine)"
        )
    if bar is not None:
        bar.update(n_pairs)
        bar.close()
    return all_outputs
