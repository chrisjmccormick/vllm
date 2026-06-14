# `vllm/intersection/` — teacher-guided intersection sampling (fork)

Private fork feature (`teacher-kv-inject`). Student + teacher run as paired
requests; the teacher reweights the student's top-p nucleus (intersection
sampling), optionally loading a pre-computed **teacher prefix KV bundle** instead
of running the teacher prompt live (`register_teacher_kv` + injection).

Entry points: `vllm/entrypoints/intersection_llm.py::generate_intersection`,
`LLM.register_teacher_kv`. Core: `ops/intersection_sampler.py` (sampler math),
`kv_inject.py` / `kv_bundle.py` (cache injection), and the V1-runner glue in
`v1/worker/gpu_model_runner.py` + `v1/worker/gpu_input_batch.py`.

## Required env (set BEFORE `LLM(...)`)

| env | default | meaning |
|---|---|---|
| `VLLM_USE_V2_MODEL_RUNNER` | (auto) | **must be `0`** for injection — all the fork's runner-level hooks live on the **V1** `GPUModelRunner`; vLLM now defaults to the V2 runner, where they don't exist |
| `VLLM_ENABLE_V1_MULTIPROCESSING` | `1` | **must be `0`** for injection — else the EngineCore is a subprocess and `LLM.register_teacher_kv` can't reach the runner |
| `VLLM_INTERSECTION_ALWAYS` | `0` | `1` = guide every step (no `<think>` gating); needed for base models with no think tags |
| `VLLM_INTERSECTION_DISJOINT_COUNTS` | `0` | `1` = re-enable the `intersection_n_disjoint` diagnostic (see Throughput below) |

`register_teacher_kv` raises a clear error if the first two are unmet.

## Throughput: per-step host↔device syncs (why two telemetry features are OFF)

Measured on Qwen3-8B-Base, A100-80GB, cudagraphs, 256 seqs, fixed 512-tok decode,
false teacher (teacher prompt == student prompt, so the only variable is the
intersection machinery). Matched-work overhead = `T_intersection / T_raw_2N` at
equal sequence count:

| condition | overhead vs raw |
|---|---|
| intersection, telemetry ON | **+16.7%** |
| intersection, telemetry OFF (default) | **+2.5%** |

So ~**85% of the overhead was host↔device memory movement**, not compute. The
intersection sampler math itself is ~2.5%. The cost was a single GPU→CPU
`.tolist()` **per decode step** in
`InputBatch.snapshot_intersection_disjoint_counts` (~4.4 ms/step): on a
memory-bandwidth-bound decode it forces the CPU to wait for the step's GPU work,
destroying async-scheduling overlap. (Eager vs cudagraph overhead was identical —
the sync stalls both, which is why it's easy to misattribute to compute.)

Two diagnostic features are therefore **OFF by default**:
- **Disjoint counting** (`intersection_n_disjoint`) — gated by
  `VLLM_INTERSECTION_DISJOINT_COUNTS` (`gpu_input_batch.py::_DISJOINT_COUNTS`).
- **Think-close phase tracking** — already short-circuited whenever
  `VLLM_INTERSECTION_ALWAYS=1` (`update_intersection_phases` returns immediately),
  so it costs nothing in the base-model config we use. Its `.tolist()` only fires
  if you run with think gating (`ALWAYS=0`).

Note: `4d9f2f678` ("defer disjoint-tally off the decode hot path") **reduced** the
per-step sync count (2 syncs + a Python loop → 1) but did **not** move it off the
per-step path — `snapshot_*` is still called every step from the
`ModelRunnerOutput` construction. This gating finishes that job by skipping it.

## Proper fix (deferred until these features are wanted)

The disjoint count is consumed per-rollout at finish, and `condense()` only
reorders rows when requests are removed — so between finishes the row-indexed
on-device tally is stable and never needs a host sync. The right fix keeps the
telemetry AND the throughput:
- reconcile to the host **only on steps where intersection requests finish**, or
- carry the per-row tally through `condense()` like other batch state and read it
  to host once at finish.

Both need this-step finish info plumbed to the `snapshot_*` call site (or into
`condense`), which isn't cleanly available there today — hence deferred. Re-enable
the flag to pay the per-step cost in the meantime.
