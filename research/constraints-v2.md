# Fixed constraints: quality-first Chronos-2 autoresearch

**Status:** Approved for local research by the owner's instruction to run v2 / RFC 2. Follow [RFC 0002](../docs/rfcs/0002-quality-first-autoresearch.md). Independent promotion access remains unprovisioned; no release promotion is authorized. The active `.auto/` protocol records the current phase and executable development diagnostics.

## Objective order

1. Correct inference and preserve task/model semantics.
2. Repair raw nine-quantile fidelity, crossing and task-level quality failures.
3. Recover performance within each declared context profile.
4. Qualify independently before changing a released artifact.

Faster execution never buys permission to fail quality. Lower average loss never buys permission to fail fidelity, calibration or a task-level gate.

## Non-negotiable constraints

### Scope and writable surface

- Modify inference, candidate artifact generation and declared diagnostic instrumentation only.
- Treat the approved RFC, constraints, scoring, references, thresholds, task manifests, eligibility, aggregation, benchmark runtime and promotion policy as protected. Harness changes require a separate reviewed change before experiments resume.
- Keep `199bc16` and production's P0 API compatible. Do not silently expand production limits or deploy benchmark artifacts.
- Do not push a candidate to main, deploy to Cloudflare, or change the qualified incumbent without explicit promotion approval.

### Forecast semantics

- Use the pinned Chronos-2 checkpoint and its native quantile heads. Verify the nine decile row mappings explicitly.
- Both engines must receive the same float32 history, missingness, cutoff, context, horizon, quantiles and grouping semantics.
- No precomputed predictions, reference-output substitution, dataset-specific code paths, test-ID branching or benchmark-data caching as inference.
- No access to future observations for calibration, packing, clipping, rank selection, routing or prediction.
- Do not silently impute, delete observations, shorten histories, drop targets, flatten groups, ignore covariates or alter seasonality. Approved adaptations must be identical for both engines and labeled.
- Raw outputs must be scored and retained. No hidden quantile sorting, clipping, smoothing, median replacement or interpolation. A separately approved monotone serving policy needs its own version and matched FP32 comparison; it does not qualify raw outputs.
- Shape-based dispatch is allowed; dataset-, value- or evaluation-phase-based dispatch is not. Arithmetic changes, including accumulation order, require fidelity checks even if algebraically exact over real numbers.

### Evaluation integrity

- Existing exposed validation and all public benchmark diagnostics are discovery evidence, not fresh independent evidence.
- Freeze development and promotion selection rules, hashes, gates, weighting and budget before tuning.
- Keep promotion data and policy outside the optimizer's read/write authority. Never inspect hidden examples or per-case promotion diagnostics during tuning.
- Evaluate one frozen finalist per research family. A promotion failure stops that family. Do not tune against the same holdout and retry; obtain genuinely fresh independent evidence for a later attempt.
- Identify tasks by full definition, not dataset name. Freeze series, targets, windows and effective contexts before executing a candidate.
- No candidate-specific exclusions. A missing output, failed task, timeout or unexpected eligibility change fails the run. Infrastructure retries must preserve the failed attempt and keep model/configuration fixed.
- Score expanded campaigns with pinned official `fev`; preserve legacy scoring separately. Never simplify denominators or silently omit zero-baseline/undefined metrics.
- Maintain explicit supported, adapted, unsupported, failed and incomplete task counts. A sampled or partially completed campaign is never a full benchmark reproduction.

### Frozen acceptance policy

After approval, enforce **all** RFC 0002 gates, not a convenient subset:

- All legacy P0 gates unchanged.
- Expanded per-case standardized mean absolute deviation ≤0.20 and maximum ≤1.0.
- Per suite/profile task-geomean SQL, WQL and MASE degradation ≤1% versus FP32.
- Every eligible task's SQL, WQL and MASE degradation ≤5%.
- Additional quantile-crossing rate ≤0.25 percentage points per suite/profile and ≤1 percentage point per task, for both position and adjacent-pair definitions.
- No increased suite-mean standardized crossing severity; report maximum severity too.
- Expanded additional absolute p10–p90 coverage error ≤2 percentage points versus FP32, relative to nominal 80% coverage.
- Complete finite predictions and required metrics; zero-baseline loss regressions fail explicitly.
- Compare with FP32 and the qualified incumbent. Improving a failing incumbent is not sufficient qualification.

Do not relax a failed bound, redefine a category or invent an exception after seeing candidate results. If a gate appears unsound, stop; propose a prospective protocol revision and require new independent evidence.

### Resource measurement and claims

- Use isolated matched processes, pinned hardware/runtime, batch one and one CPU core for the primary comparison. Label other batching/threading configurations separately.
- Measure full-request CPU, warm wall time, p95 wall time, initialization, first forecast, resident RSS and process peak RSS. Record WASM linear memory additionally, not instead of RSS.
- Never compare Python RSS to an engineered WASM memory proxy. Never equate workstation process RSS or linear pages with actual Cloudflare isolate memory or billed CPU.
- Measure short and long contexts separately. No long-context speed claim from a short-context result; no averaging away a failing profile.
- A speed promotion requires at least three alternating paired runs, ≥2% improvement and a paired 95% interval excluding zero. Limit p95 wall/init/first-forecast/peak-RSS regressions to 5%, unless a separately approved profile explicitly changes the budget.
- No model-init exclusion, warmup manipulation, result caching or workload reweighting to manufacture a win.

### Experiment mechanics

- Follow the autoresearch skill when starting the session. Use `experiment_run` for every attempt and `experiment_init` once per explicitly new target.
- Do not inherit a validation-rejected historical CPU best as the qualified incumbent. Freeze source, artifact and WASM digests for the actual incumbent.
- Write the hypothesis, affected profile, expected error mechanism and cost before measuring. Prefer one-factor ablations; keep calibration development-only.
- Validate hashes and run required gates before emitting the primary metric. Fail closed on missing metrics, failed checks or incomplete runs; never emit favorable sentinel values.
- A tool's automatic keep/commit is a research decision, **not** release qualification. An infeasible candidate cannot enter the qualified CPU/RSS frontier.
- Keep every attempt, including failures, with source/configuration digests and receipts. Count only completed canonical forecasts in summaries; keep aborted and duplicate attempts separately.
- Maximum 20 attempts per phase without owner extension. Stop after three failed attempts at the same mechanism and write a diagnosis. No unbounded rank, threshold or layer-selection sweeps.
- Stop immediately on protocol drift, suspected leakage, scorer disagreement or reference mismatch. Do not repair the evaluator while continuing the optimization loop.

## Required handoff

State: **qualified**, **rejected**, or **incomplete**. Include task coverage/adaptations, raw-versus-served behavior, worst-case failures, quality deltas, paired resource evidence, confidence intervals, artifact/source hashes and remaining deployment limitations. Do not claim the failures are repaired until executable gates and independent promotion both pass.
