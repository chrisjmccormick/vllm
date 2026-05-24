# SPDX-License-Identifier: Apache-2.0
"""Teacher-guided intersection sampling via paired vLLM requests."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from tqdm.auto import tqdm

from vllm.entrypoints.llm import LLM
from vllm.inputs import TokensPrompt
from vllm.intersection.extra_args import (
    DEFAULT_THINK_CLOSE_ID,
    intersection_extra_args,
)
from vllm.outputs import RequestOutput
from vllm.sampling_params import SamplingParams


def generate_intersection(
    llm: LLM,
    pairs: Sequence[tuple[list[int], list[int]]],
    sampling_params: SamplingParams,
    *,
    think_close_token_id: int = DEFAULT_THINK_CLOSE_ID,
    use_tqdm: bool | Callable[..., tqdm] = True,
) -> list[RequestOutput]:
    """Run teacher-guided intersection sampling for pre-tokenized prompt pairs.

    Each pair is (student_token_ids, teacher_token_ids). Submits 2 requests
    per pair internally; returns **student completions only** — teacher
    sequences are never included in the result (option 2: drop teacher output).

    Teacher prompts must be pre-built upstream.
    """
    if not pairs:
        return []

    prompts: list[TokensPrompt] = []
    params: list[SamplingParams] = []
    n_pairs = len(pairs)

    for pair_id, (s_ids, t_ids) in enumerate(pairs):
        sp = sampling_params.clone()
        sp.extra_args = {
            **(sp.extra_args or {}),
            **intersection_extra_args(
                role="student",
                pair_id=pair_id,
                think_close_token_id=think_close_token_id,
            ),
        }
        tp = sampling_params.clone()
        tp.extra_args = {
            **(tp.extra_args or {}),
            **intersection_extra_args(
                role="teacher",
                pair_id=pair_id,
                think_close_token_id=think_close_token_id,
            ),
        }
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
