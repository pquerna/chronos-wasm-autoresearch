# RFC 0002: Quality-first Chronos-2 autoresearch reset

- **Status:** Approved for local research by the owner's instruction to run v2 / RFC 2. Independent promotion access remains unprovisioned; no release promotion is authorized.
- **Scope:** Repair forecast fidelity and uncertainty failures, then optimize resource use within separately declared context profiles.
- **Supersedes:** The CPU-first research objective for the next session, not RFC 0001, historical receipts, or the released API.
- **Agent constraints:** [`../../research/constraints-v2.md`](../../research/constraints-v2.md).

## 1. Why reset

The specialized engine is useful, but its original qualification did not establish general Chronos-2 equivalence. The release combines INT8 weights, dynamic INT16 activations, FP32 operations, and a rank-192 singleton group projection. Its error must not be attributed to quantization alone.

The expanded nine-quantile campaign exposed failures that aggregate scores concealed:

| Evidence | Observation | Consequence |
| --- | --- | --- |
| 512-context sampled campaign | All 224 task definitions scored; 3,800 paired forecasts | Broad discovery coverage, not full benchmark reproduction |
| fev-bench, 512 context | Task-geomean SQL +0.482%, MASE +0.988% versus FP32 | Small average differences do not establish task-level safety |
| Nine native deciles | Task-average crossing rates about 12–15% for WASM versus 2–3% for Python across suites | Uncertainty consistency is a first-class failure |
| Fidelity | Some worst standardized deviations exceed the existing 1.0 limit | An aggregate pass cannot override a numerical failure |
| 8,192-context sampled pass | At this writing, 178 task results; GIFT incomplete. Completed fev-bench uses about 16% more CPU than FP32 | Short-context speed claims cannot be extended to long contexts |
| Process memory | Roughly 196–205 MiB WASM/workerd versus 869–880 MiB Python at 512 context | Actual process RSS is lower, but this is not proof of Cloudflare isolate fit |

These are observations, not proposed acceptance thresholds. The 512 campaign selected up to 16 dataset items and the final window; the long-context pass selected up to one item and the final window. Both run batch-one, single-core, independent targets, without covariate use or cross-learning. The summaries above are task-geometric-mean paired loss ratios, not published leaderboard scores.

Discovery receipts currently live in `.cache/official/all-task-nine-quantiles/report.json` and `.cache/official/all-task-long-context/report.json`. They are local, gitignored evidence, not durable published result artifacts. Archive their hashes, configuration, completed records and provenance before starting experiments. Never rewrite a partial run as complete.

Repeated validation-directed compression tuning also compromised independence for that candidate family. The expanded public results are now discovery evidence too. Neither can be presented as untouched validation for subsequent fixes.

## 2. Goal and non-goals

**Goal:** Recover trustworthy forecast distributions and bounded numerical error before accepting additional CPU improvements. Establish whether short- and long-context implementations need different kernels or an explicitly unsupported profile.

**Non-goals:** Win a public leaderboard by adapting task selection; retrain on benchmark futures; silently repair quantiles; reproduce cross-learning using an independent-series engine; or deploy during routine research.

The production release at `199bc16`, its three-quantile contract, and its quality gates remain unchanged. Expanded support stays in a separate benchmark build until independently qualified. No new quality result retroactively invalidates a historical receipt's stated scope, and no historical receipt qualifies the expanded scope.

## 3. Profiles and comparison contract

Freeze separate profiles before measuring:

1. **Released P0:** Context 16–512, horizon 1–64, finite univariate input, p10/p50/p90. Preserve the existing contract and gates.
2. **Expanded short:** Context 1–512, supported horizons through 1,024, nine native deciles; explicitly specify partial-missing-value behavior.
3. **Expanded long:** Context through 8,192 with the same quantiles and horizon bounds. Freeze a workload independent of the short profile; do not average away long-context losses.

For every paired forecast, both engines receive identical float32 observations, missing-value masks, cutoff, effective context, horizon and quantile levels. Target grouping, covariate behavior, and context truncation must match. Native target semantics may not be replaced with a different forecasting method.

Freeze a task ledger containing the complete task-definition hash, dataset/revision, item IDs, target names, cutoffs, context lengths, seasonalities, window counts, adaptations and exclusions. Dataset configuration names alone are not unique task IDs. Distinguish:

- supported, **unmodified** tasks;
- adapted tasks, with every adaptation named;
- unsupported tasks;
- infrastructure failures and incomplete attempts.

Do not drop difficult inputs after seeing a candidate's output. Specify treatment of entirely missing histories/truth and unsupported inputs before freezing eligibility. Both engines must score the same eligible panel. No imputation or target flattening may be hidden in the adapter.

Use pinned `fev` task scoring for the expanded campaigns. Preserve full-history seasonal scaling even when the inference context is capped. Keep legacy scoring unchanged. Report SQL, WQL and MASE separately; do not invent an interchangeable composite. Zero-baseline metrics require explicit treatment: equal zeros are neutral, any positive loss against zero is a regression, and undefined metrics retain their counts and reasons. Never silently omit unfavorable ratios.

## 4. Evaluation-integrity reset

### Three panels

- **Discovery:** Existing public results, exposed validation, and synthetic stress cases. Detailed diagnostics are allowed; no independence claim.
- **Frozen development:** New, reproducible tuning panel stratified by frequency, context/horizon, missingness, scale, intermittency, and target type. Include both aggregate and worst-case tests.
- **Independent promotion:** Fresh series/source families or application workloads selected and held by a separate evaluator. Non-overlapping windows alone are insufficient when their series/families drove tuning. The optimizer cannot read its contents or detailed per-case feedback during iteration.

Before tuning, archive selection rules, input/reference hashes, gates, weighting, candidate budget and stopping rules. Holdout data and runner policy must be outside the optimizer's writable scope. A local hash check alone is not an access-control boundary.

Evaluate one frozen finalist per declared research family on promotion evidence. On failure, stop that promotion attempt; do not tighten a rank, layer list, clipping rule or exception against the same holdout. Any exposed holdout becomes discovery material. A later promotion needs genuinely fresh evidence, not a relabeled split.

## 5. Acceptance gates

All rows are conjunctive. Quality is not a weighted objective that faster execution can compensate for. The expanded gates below are proposed policy; approve and freeze them before running candidates, never after viewing failures.

| Area | Proposed gate |
| --- | --- |
| Validity | Complete expected output shapes and quantile levels; finite predictions; no crashes or missing required metrics. Unexpected exclusions fail. |
| Legacy behavior | All existing P0 correctness, fidelity, quality, coverage and memory gates continue to pass unchanged. |
| Expanded fidelity | Per forecast case, mean absolute deviation ≤0.20 and worst absolute deviation ≤1.0, in observed-history standard deviations; constant histories use the existing upstream `1e-5` convention. Report p95 and lead-specific errors too. Missing histories use only finite observed values; entirely missing histories follow the frozen eligibility policy. |
| Suite quality | For each profile and suite separately, task-geomean SQL, WQL and MASE degradation ≤1% versus stock FP32. No cross-suite compensation. |
| Task quality | Each eligible task's SQL, WQL and MASE degradation ≤5%. Low-count tasks still gate; do not delete them. Interpret uncertainty with predeclared paired intervals and publish denominators. |
| Quantile crossings | Additional crossing rate versus FP32 ≤0.25 percentage points overall per suite/profile and ≤1 percentage point per task. Gate both the fraction of forecast positions with any adjacent crossing and the fraction of adjacent pairs crossed. Equality is not a crossing. |
| Crossing severity | Report standardized sum and maximum of `max(q_i - q_(i+1), 0)`. Reject increased suite-mean severity versus FP32; freeze normalization and zero-baseline handling before execution. A lower crossing count cannot conceal larger inversions. |
| Coverage | Preserve the legacy rule. Expanded p10–p90 additional absolute coverage error relative to 80% nominal ≤2 percentage points versus FP32, per suite/profile. Report all decile reliability and inner interval coverage as diagnostics. |
| Performance | Only compare quality-feasible candidates. At least three alternating incumbent/candidate pairs on the pinned host. A speed promotion needs ≥2% improvement and a paired 95% interval excluding zero. Use the frozen workload's declared metric, not the best shape. |
| Resource regressions | No >5% regression in p95 warm wall time, initialization CPU, first-forecast wall time or measured peak process RSS for a supported profile. Any deliberate trade-off needs a separately approved profile and budget, not a silent exception. |
| Deployment | Retain the existing P0 engineered-memory gate as a local filter. Actual Cloudflare isolate-memory and execution-limit compliance must be measured before making deployment claims; workstation RSS and the proxy prove neither. |

Compute aggregate quality with fixed, equal task weights after the official per-task aggregation. Report both candidate-versus-FP32 and candidate-versus-qualified-incumbent deltas. Establish the incumbent's own expanded failures: beating a failing incumbent does not satisfy an FP32-relative gate.

A benchmark can produce useful exploratory results while failing these gates. Such a candidate is **not quality-qualified**, regardless of the experiment tool's automatic keep decision.

## 6. Raw and served forecasts

Always retain and score raw native outputs. Do not sort, clip, interpolate, smooth, clamp interval widths, or replace outputs to conceal model errors.

A monotonicity-enforcing serving policy may be investigated only as a separately approved, versioned behavior. Predeclare it, apply the identical policy to FP32 and WASM in a separately labeled comparison, and report raw and served quality, calibration, median movement and distortion. A policy-layer fix does not qualify the raw model or excuse the raw fidelity gate. Never replace a median or tail from stored reference forecasts.

## 7. Research sequence

### Phase A — trustworthy diagnostics and baseline

1. Archive current discovery receipts and finalize incomplete task accounting without changing the workload.
2. Pin exporter, model, nine trained output-head rows, normalization, missing-value masks, patch positions, attention masks, and output/quantile indexing. Add shape and mapping assertions.
3. Build a diagnostic FP32/no-low-rank WASM baseline using the same checkpoint. It may exceed production memory and is not a deployable candidate. Compare intermediate tensors on development inputs to distinguish implementation errors from expected approximation error.
4. Run predeclared, one-factor ablations: full-rank versus rank-192 singleton projection; weight precision; activation precision; and output-head precision. Costs are measured, not assumed. Use development histories only for calibration, never future values.
5. Include boundary shapes, partial missingness, constant/tiny-scale signals, long horizons, and 8,192-context attention. Check quantile mappings and output rows before interpreting compression as the sole cause.

**Exit:** Every raw failure has a reproducible diagnostic and implementation defects are separated from approximation limitations. If the exact diagnostic baseline fails fidelity, stop approximation tuning and repair correctness first.

### Phase B — quality recovery

Prefer removing the identified error source over another validation-guided rank sweep. Candidate hypotheses include restoring the singleton projection, allocating precision to sensitive projections/output heads, and development-calibrated quantization that preserves uncertainty channels.

Each attempt states one hypothesis, affected profile, expected fidelity mechanism and cost. Numerical operator reconstruction error is a diagnostic, not a bound on end-to-end forecast quality. No compression scheme is accepted merely because it preserves an idealized FP32 identity.

**Exit:** A candidate passes the entire frozen development panel, including raw crossings and per-task limits. A candidate that only repairs aggregate loss does not exit this phase.

### Phase C — performance recovery

Only after Phase B, optimize kernels, packing and allocations. Investigate long-context attention and dense matrix behavior separately from short-context SIMD tiles. Permit shape dispatch only from public dimensions/capabilities, never dataset identity, values, expected forecasts or evaluation phase.

Preserve mathematical semantics unless the attempt is explicitly labeled approximate and requalified. Do not assume a real-valued algebraic identity is bitwise exact after changed accumulation order or quantization. A long-context CPU regression cannot disappear into short-profile weighting.

Use CPU and peak process RSS as co-equal Pareto objectives only within the quality-feasible set and an approved profile. Latency and initialization remain gates. Prefer keeping the existing short path and declining unsupported long-context claims over shipping an unqualified general-purpose path.

### Phase D — independent promotion

Freeze candidate source, artifact, WASM and policy digests. Evaluate once with the independent evaluator; run legacy packaging, concurrency and R2 checks; repeat paired resource measurements. Publish the complete task ledger, exclusions, raw/served distinction, failures, confidence intervals and environment.

Promote only if all gates pass. Otherwise preserve the candidate as rejected research and leave the release untouched. Actual Cloudflare testing follows local qualification and requires explicit deployment approval.

## 8. Experiment controller

Start a **new target/session** for this quality-first reset; do not inherit the historical 19 ms best from a validation-rejected candidate. Initialize once, following the autoresearch skill. Record the qualified incumbent's digests and feasibility status explicitly.

Use `experiment_run` for every attempt, including ablations. Checks run before a primary optimization metric is emitted. A script failure, timeout, missing metric, infeasible output or manifest mismatch must fail closed, never emit a favorable sentinel. In the quality-recovery phase, predeclare one development objective such as excess crossing rate, retain all other gates, and clearly distinguish research keeps from release qualification. Reinitialize only for an explicit phase/target change; do not repeatedly reset history to accept regressions.

Do not update the qualified incumbent merely because a tool saved or auto-committed a development attempt. Promotion is a separate evaluator-controlled operation. Maintain an auditable rejected-attempt ledger, including timing failures and incomplete runs.

Budget: at most 20 attempts per phase unless the owner approves an extension. After three failed attempts at the same mechanism, stop and write a diagnosis; do not continue an unbounded rank/threshold sweep. A frozen promotion failure ends that promotion family until fresh independent evidence is available.

## 9. Implementation deliverables

Before autonomous tuning begins:

- [ ] Approve this protocol and numerical gates; freeze the candidate budget.
- [ ] Archive the discovery results with checksums and explicit sampled/partial status.
- [ ] Freeze profiles, eligibility, complete-definition task IDs and aggregation/zero-score rules.
- [ ] Build independent test selection and evaluator-controlled promotion access.
- [ ] Add executable crossing-count/severity, task-level, coverage and fidelity gates.
- [ ] Add manifest-integrity checks and resumable accounting that excludes aborted/duplicate attempts from canonical summaries.
- [ ] Add tests for quantile mappings, missing masks, context/horizon boundaries, all-zero/constant inputs and unchanged production behavior.
- [ ] Pin benchmark dependencies, hardware, thread counts, runtime and dataset/model revisions.
- [ ] Add isolated, matched CPU/wall/RSS/init measurements and paired uncertainty estimates.
- [ ] Make the experiment controller reject invalid candidates before reporting its primary metric; separate research keep from qualified promotion.

At completion, publish a reproducible report with all candidate failures and an explicit **qualified / rejected / incomplete** outcome. Do not describe this RFC itself as implementation, independent validation or a fixed model.
