# RFC 0003: Closest-to-FP32 quality under the Workers memory ceiling

**Status:** Superseded by [RFC 0004: resident student distillation](0004-resident-student-distillation.md). The owner rejected per-forecast large-model streaming as a Workers mismatch. Retained as a design record only; do not activate or implement this target by default.

**Machine-readable target:** [workers-memory-quality.json](../../research/targets/workers-memory-quality.json).

## Decision

Make RAM a hard feasibility constraint and forecast quality the optimization objective. CPU cannot compensate for exceeding memory, and tiny runtime wins cannot compensate for quality failures.

The current resident-artifact architecture cannot satisfy this target. Its successful development prototypes require 518 MB raw / 459 MB compact artifacts and roughly 550–605 MiB recorded process RSS. Lossless compression alone has not made them Worker-sized. Process RSS is not isolate memory, but the hundreds of megabytes reserved for weights alone already defeat the intended envelope.

**Change the architecture to execute one encoder layer at a time from R2.** Model size on R2 may exceed RAM; the simultaneous resident working set must not.

## 1. Memory target

Assume the Workers 128 MB memory ceiling and verify the actual deployed configuration. Use a conservative numerical ceiling of **128,000,000 bytes**, with a desired working set at or below **112,000,000 bytes**. Do not confuse decimal MB with MiB.

Planning allocations, not measurements:

| Resident component | Budget, decimal MB |
| --- | ---: |
| FP32 input/output embeddings, shared/final parameters | 24 |
| One reusable encoder-layer arena | 34 |
| Scratch and forecast state, including long context | 32 |
| Rust stack, allocator overhead and metadata | 5 |
| JS/runtime and bounded I/O allowance | 16 |
| **Planned total** | **111** |
| **Remaining to conservative ceiling** | **17** |

The FP32 encoder has approximately 396 MB of matrix weights across 12 layers, roughly 33 MB per layer. Keeping all 12 is unnecessary for sequential inference. Fixed input/output parameters require roughly 22 MB. Those sizes make the architecture plausible; they do not establish actual runtime/isolate usage.

Cap WASM memory at 1,464 pages = **95,944,704 bytes**. Preallocate bounded arenas and scratch, rather than allowing request-history-dependent capacity growth. Never silently truncate a profile if its allocations do not fit. Fail closed.

Provider-enforced limit stress and allocation accounting are mandatory. Record actual isolate data where exposed; if a trustworthy peak is unavailable, say so and do not claim measured headroom. WASM pages and Linux process RSS alone are not proof of isolate compliance.

## 2. Streaming architecture

### Artifact layout

Replace the monolithic dual-precision artifact with a pinned manifest containing:

- one hot FP32 object: input/output embeddings, native quantile rows, shared register and final normalization;
- 12 original FP32 encoder-layer objects;
- optionally 12 existing LS-INT8 encoder-layer objects;
- model revision, format version, dimensions, precision, FF permutation/order, exact object sizes and per-object SHA256 digests.

The two encoder precisions may coexist **on R2**, not simultaneously in RAM. Freeze these representations before scoring; do not select per-layer precision based on validation failures.

### Worker/Rust execution

1. Initialize hot parameters, state/scratch and one fixed layer arena.
2. Admit one active forecast per isolate; bound queued requests and bodies. Do not create a second model instance under concurrency.
3. Normalize/embed the request and retain its hidden state.
4. Choose a declared precision mode for the entire forecast.
5. For each encoder layer: stream directly into the same arena with bounded BYOB chunks, verify its digest, execute it, release all weight views, and overwrite the arena for the next layer.
6. Apply final normalization and the hot native output head.
7. Reset request state on success or failure. Keep only hot parameters and bounded scratch/arena allocations between requests.

Do **not** use `response.arrayBuffer()` for a full layer and then copy it into WASM: that would create two large resident copies. No next-layer prefetch/double-buffering in the initial implementation. Hash incrementally and execute only after verification succeeds.

Suggested ABI boundaries: initialize hot parameters; begin forecast; reserve/load current layer; validate/step layer; finish forecast. Layer matrix views are relative to the current arena and cannot survive its overwrite. Preserve the existing operation and accumulation order so storage changes do not become hidden numerical changes.

## 3. Two explicit precision modes

### First feasibility baseline: streamed RFC2 control

Preserve the computations that already passed frozen development checks:

- FP32 input/output parameters;
- original full-rank group V/O;
- original FP32 encoder and native activations for every history length 1–16;
- the existing fixed-code LS-INT8 encoder path for longer histories.

Fetch only the selected layer representation. This removes duplicate resident encoders without changing the model path, precision boundary or original FF ordering.

**First acceptance milestone:** reproduce A35's development quality under the hard memory architecture. Do not invent another rank/precision sweep while changing the loader.

### Quality ceiling: streamed full FP32

Use original FP32 encoder layers for every history. This removes encoder quantization and rank approximation without retaining the full model in RAM. Compare against stock Python on exactly the same history, horizon, quantiles and independent-target semantics.

This is the strongest quality-first baseline. It is not necessarily fast: without an encoder cache it reads approximately 400 MB per forecast. Do not promise Worker latency or R2 cost before measuring.

The previous full-FP32 WASM diagnostic failed RFC2's literal zero-increased-severity rule at floating-point roundoff scale. Preserve and report that result. Streaming does not authorize a hidden tolerance or retroactive pass. The already passing mixed-precision mode remains a separate feasibility baseline; any roundoff-policy amendment requires prospective review and fresh evidence.

## 4. Profiles, not benchmark shortcuts

Initial implementation milestone: context 1–512, horizon 1–64, nine native deciles. Preserve the released three-quantile API separately.

The final target also includes:

- context through 512 / horizon through 1,024;
- context through 8,192 / horizon through 1,024.

Gate and report each profile separately. A short-profile success does not qualify long context, and unsupported profiles must remain explicit. Do not quietly cap histories or drop difficult tasks to meet RAM. Multivariate/covariate/cross-learning semantics remain unsupported unless separately implemented and qualified; this is not a full-paper reproduction.

## 5. Objective and hard gates

Primary quality objective: minimize the maximum across profiles of equal-task-weighted mean standardized forecast deviation from matched stock FP32. Freeze exact aggregation before the first experiment. Retain per-case means/maxima, official SQL/WQL/MASE, reliability, interval coverage and both crossing definitions/severity.

A candidate is infeasible if it exceeds the memory limit, violates bounded-buffer/concurrency rules, fails correctness/quality, silently changes eligibility, or produces incomplete measurements. Do not emit a favorable primary metric for an infeasible candidate.

Preserve RFC2's numerical/quality thresholds, zero-scale conventions, reference revisions, immutable eligibility and no-output-repair restrictions. Do not compensate for a failure with faster CPU or average it across profiles. Existing exposed public results are development evidence; independent promotion remains externally controlled and unprovisioned.

## 6. Measurement and the latency trade-off

Measure initialization, first forecast, warm CPU/wall p50/p95, allocator and linear-memory high water, bounded JS/R2 buffers, process RSS separately, R2 bytes/requests, repeated-call stability and provider-limit behavior under maximum shapes and bounded concurrency.

Two separate campaigns are needed:

1. **Quality:** identical fixed windows and official scoring, with fidelity against matched stock FP32.
2. **Resources:** repeated pinned runs plus separately approved Cloudflare hard-limit stress. No production deployment is implied by this RFC.

Quality/RAM comes first because that is the requested target. There is no agreed latency SLA yet. If full FP32 streaming is too slow, compare the already defined LS-INT8 streaming mode; do not weaken quality or shrink the workload. Later prefetch, caching or batching requires explicit memory accounting and requalification.

## 7. Implementation order

1. Split/pin artifacts and verify per-layer reconstruction against existing artifacts.
2. Add bounded layer-arena Rust execution; preserve numerics and original FF order.
3. Add sequential verified R2 streaming with bounded admission and no large JS copies.
4. Run the streamed RFC2 control and memory stress across declared profiles.
5. Run the full-FP32 quality ceiling; publish quality, RAM and R2/latency costs together.
6. Provision independent evidence and an agreed resource/latency policy before any release promotion.

**Done means:** a measured, memory-feasible inference path with reproducible quality—not a small file, a process-RSS proxy, a successful dry run, or an unmeasured budget spreadsheet.
