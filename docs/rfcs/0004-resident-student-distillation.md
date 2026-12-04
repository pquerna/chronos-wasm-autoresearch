# RFC 0004: A resident, distilled forecasting student for Workers

**Status:** Superseded by [RFC 0005: canonical resident mixed-precision Chronos-2 WASM engine](0005-resident-mixed-precision-chronos-2.md). Retained as a design record only; do not activate or launch paid from-scratch student training under this proposal.

**Replaces:** RFC 0003's per-forecast layer-streaming proposal. **Preserves:** the released model, historical results and RFC2's immutable evaluation records.

**Executable-target design:** [workers-resident-student.json](../../research/targets/workers-resident-student.json). This file is a specification, not yet an executable benchmark.

## 1. Decision and success definition

Train a smaller model to approximate the pinned Chronos-2 teacher's forecasting ability. Keep the entire student resident in one Worker isolate. Start with **FP32 inference**, not aggressive post-training compression. There must be no teacher call, disk access, per-forecast weight fetching, stored-forecast lookup or large-model fallback at serving time.

A compact student is a **new versioned forecasting model**, not the original Chronos-2 checkpoint or a numerically equivalent compression. Success means near-teacher predictive accuracy under a real memory constraint, not identical forecasts on every input.

### Proposed release bar, frozen before training

- Hard memory envelope: conservative **128,000,000 bytes**, with a desired working set **≤112,000,000 bytes**. Verify the actual provider configuration; do not confuse MB and MiB.
- Quality goal: ≤1% aggregate degradation versus matched stock FP32; proposed hard promotion limit: ≤2% in each of SQL, WQL and MASE, separately per suite/profile. Each nondegenerate task must remain within 5%. These are goals/limits, not a promise that a 13M-parameter student can achieve them.
- Additional absolute p10–p90 coverage error versus the teacher's error from nominal 80%: ≤2 percentage points per suite/profile. Publish all-decile reliability and interval widths.
- No crossed quantiles in raw student output; finite forecasts and complete expected outputs. Do not hide collapsed intervals or undercoverage behind this requirement.
- Exact task eligibility and official scoring remain fixed. For teacher-zero losses, require a separately reported absolute normalized pinball-loss increase ≤1e-4 rather than silently dropping ratios or adding an after-the-fact denominator. Undefined official scores retain their counts/reasons and paired eligibility. Finalize this edge-case policy with the evaluator before any training run.
- Predictive quality must qualify on fresh evaluator-controlled evidence. Existing public results are exposed development/discovery evidence, not a new holdout.
- CPU, latency, startup, warm R2 traffic and concurrency also require measurement. No speed claim without the full paired protocol and no release before an owner-approved latency policy.

The old compressed engine's teacher-fidelity gates do **not** become student predictive-accuracy gates by implication. Report the student's teacher deviation, including all old diagnostics, but do not claim it passed the old numerical-equivalence contract. The original release and its gates are unchanged. This new contract requires prospective approval, not retroactive acceptance of any failed compression candidate.

## 2. What the previous work changes about this plan

| Observation | Design response |
| --- | --- |
| INT8 output rows caused major crossing failures even with an FP32 encoder | Keep input embedding, normalization and the entire student output head FP32 initially; model uncertainty explicitly |
| Fixed rank-192 restoration, rotations, quantile-difference coding and mean-bias fixes were insufficient | Do not initialize a post-hoc rank/threshold sweep; train a smaller architecture end-to-end |
| Single-patch/constant histories were extremely sensitive | Include short, constant, tiny-scale and high-offset/low-variance examples in training and a separately seeded stress suite; no large-model fallback |
| Full-precision fallback recovered development quality but needed hundreds of MB | The teacher is training-only; no teacher weights or fallback sideplanes enter the student artifact |
| Warm short-context gains disappeared at long context | Train and measure long context explicitly, with separate profile results and bounded scratch |
| Validation feedback was repeatedly exposed | Separate training, development, public discovery and externally held final qualification before starting |
| Process RSS was confused with Worker viability | Account for all resident allocations and validate under the actual Workers limit; report process RSS separately |

## 3. Concrete student architecture

Primary architecture **S8-384**:

- Eight encoder blocks, hidden width **384**, six time-attention heads of width64.
- FF width **1024**, ReLU; RMS normalization and residual connections.
- Input/output patches of16, a shared register token, time encoding and RoPE. Keep time-attention head structure distinct from hidden-state width changes.
- Replace teacher singleton group attention with a learned **384×384 token-local linear residual mixer**, preceded by RMS normalization. This is trained student capacity, not a claim to support cross-learning. For a singleton, the teacher's group block itself acts as a token-local projection.
- Shared patch-input residual MLP:48→1024→384 plus48→384 skip.
- Output residual MLP:384→1024→144 plus384→144 skip, representing16 leads ×9 quantile parameters.
- Stable, explicitly specified normalization in both training and Rust: finite-observation statistics accumulated in float64, zero standard deviation uses1e-5, model/arcsinh computations FP32. Teacher predictions are transformed into the student's normalized space for distillation; do not assume their internal normalizers are identical.
- Partial missing observations use masks. Entirely missing histories follow a frozen explicit rejection policy. No candidate-specific input exclusions.

Parameter accounting includes biases, three RMS gains per block, final gain and a two-row register embedding:

| Fixed candidate | Blocks / width / FF / heads | Parameters | Raw FP32 parameter bytes |
| --- | --- | ---: | ---: |
| **Primary S8-384** | 8 /384 /1024 /6 | **13,259,936** | **53,039,744** |
| Depth alternative S10-384 | 10 /384 /1024 /6 | 16,309,664 | 65,238,656 |
| Width alternative S8-448 | 8 /448 /1152 /7 | 17,640,672 | 70,562,688 |

These are calculated architecture sizes, not trained-model measurements. Export padding, metadata and actual runtime allocations must be checked. All three are intended to fit FP32, without relying on INT8 quality surviving.

The candidate set is fixed at these three architectures. Do not turn it into an open width/depth/rank search. Pilot the primary first; the two alternatives diagnose capacity at a bounded cost, not an excuse to inspect final-test feedback.

### Native ordered-quantile head

For each lead, predict a median and eight raw spacing parameters. Map spacings to nonnegative values **inside the trained head** using ReLU, with initially positive spacing biases so gradients can flow. Accumulate four spacings below and four above the median in normalized/arcsinh space, then apply the shared monotone inverse transform.

This permits exact ties/point masses, important for constant and intermittent data. It is an explicit new model architecture, **not sorting/clipping a completed forecast**. Train and score the head as deployed. Keep a separate CPU/Rust monotonicity check; finite-precision implementation must not silently introduce crossings.

The teacher's raw quantiles sometimes cross. Keep those raw targets and their diagnostics; do not secretly sort them. The ordered student cannot reproduce every crossed teacher vector, so observed-label loss and calibration are necessary, not teacher matching alone.

## 4. Memory and serving contract

Planning budgets, not measured guarantees:

| Component | Maximum budget, decimal MB |
| --- | ---: |
| Entire resident student parameters/metadata | 72 |
| Scratch and request state, including long profile | 12 |
| Rust stack/allocator/code allowance | 8 |
| JS/runtime, bounded request queue and load buffers | 16 |
| **Total planning envelope** | **108** |

Use native FP32 matrix kernels that borrow existing activations: no unused INT16 quantization buffers or duplicate prepared-FP32 planes. The largest candidate's main state/scratch tensors are approximately9.2 MB before allocator/stack allowances; verify this accounting in the actual implementation. Use a fixed bounded WASM allocation policy; no request-history-dependent Vec capacity doubling. Cap linear memory at1,464 pages (95,944,704 bytes). The72+12+8 MB WASM planning allocation fits this cap; verify the actual exported graph and buffers, particularly attention and output-patch state.

- Load one approximately53 MB primary artifact once per isolate, lazily on first request, from a pinned R2 object. Stream into WASM in bounded chunks; no whole-object JS copy.
- Deduplicate concurrent initialization. Keep one model instance and one active inference/scratch arena; bound queued request bodies/admission.
- **Warm forecast R2 reads: zero. Warm forecast teacher/backend calls: zero. Disk dependency: zero.**
- Model parameters remain resident. Do not retain training adapters, optimizer state, teacher targets, teacher layers or duplicated precision planes.
- Measure initialization and cold first-request cost honestly. A once-per-isolate weight load is not a per-forecast streaming strategy.
- Validate repeated forecasts, all profile maxima, cold concurrency and failure cleanup under the actual provider limit. A Linux RSS figure or a linear-pages proxy alone does not prove isolate headroom.

Keep the original three-quantile endpoint unchanged. Introduce a distinct student artifact/model identifier and versioned nine-quantile contract. Never label the student artifact `amazon/chronos-2` or reuse a qualified Chronos artifact digest.

## 5. Data protocol before training

### Partition and provenance

Produce `distillation-data-lock.json` before the first training run. It must record source/license/revision, underlying series/entity identity, timestamp ranges, window rules and split. Resolve aliases across fev/GIFT/Chronos datasets; names or non-overlapping windows alone do not establish independence. Use exact/near-duplicate checks across sources and splits.

- **Training pool:** approved real series plus generated processes. It may use its own training future labels. Those are not evaluation futures.
- **Internal development:** disjoint entities/source groups and origins selected before training; the only panel used for architecture/checkpoint selection.
- **Public discovery:** existing exposed fev/GIFT/Chronos results and stress cases. Useful for diagnostics, never called untouched validation.
- **Final promotion:** fresh sources/application workloads selected and held by an evaluator outside optimizer access. Not provisioned yet. No fabricated claim of independence.

Do not assume a public Chronos/Monash training collection is safe: it can overlap the benchmark families already used. Audit any proposed real-data pool first. If no approved non-overlapping real pool exists, run a synthetic infrastructure pilot only and label it as such; do not qualify real-world accuracy from it.

Training teacher outputs are allowed offline distillation data. They must never be shipped as inference lookup tables or selected by runtime IDs/hashes.

### Initial window recipe

Pilot cache:40,000 training windows. Full-run initial pool:1,000,000 windows, approximately80% audited real /20% synthetic, balanced by source family rather than volume. Record actual eligible counts and estimated disk bytes before materializing. No benchmark futures enter this pool.

Context sampling:10% lengths1–16,60%17–512,20%513–2048,10%2049–8192. Horizon sampling:20%1–16,40%17–64,25%65–256,15%257–1024. Sample log-uniformly within bins and batch by length; keep case weights independent of padding/throughput. Freeze eligibility for real series unable to supply a requested window before training.

Synthetic families: AR/MA, local-level/random walk, trends and multiple seasonalities, intermittent/zero-inflated counts, changepoints, heavy tails and outliers, constant/zero and tiny-scale signals, large offsets with low variance, and masked observations. Generate training futures from the same process. Use independent training/dev/stress seeds, not the existing evaluator's seeds or stored cases. Freeze missingness and affine augmentation recipes; never alter a final test to cover a student's failures.

## 6. Teacher and target generation

Pin `amazon/chronos-2` revision `29ec3766d36d6f73f0696f85560a422f50e8498c`. Teacher inputs match the student: same float32 history, mask, cutoff, horizon and independent-target semantics, with no cross-learning or unavailable covariates.

Use teacher FP32 with autocast/TF32 disabled for target generation initially. Batched GPU execution is training infrastructure, not the canonical CPU benchmark reference; record hardware, precision and backend and audit representative targets against pinned CPU FP32. Do not silently generate BF16 targets.

Cache nine **raw FP32** teacher quantiles, training labels/masks and input provenance in immutable shards. Native decile indices are `[2,4,6,8,10,12,14,16,18]` in the pinned21-level head. Assert this mapping. Do not store FP16 target values merely to save disk: uncertainty channels were precisely where approximation hurt us.

Lossless disk compression is allowed offline. Forecast-target storage and feature caches remain on the training host, never in the Worker. Do not cache every intermediate teacher tensor; gather feature targets online for the designated training steps and discard them after the step.

## 7. Fixed initial loss and optimizer

For student's history location/scale, transform true training futures and raw teacher forecasts into `z=asinh((y-loc)/scale)`. Missing labels are masked identically across candidates.

Initial full-run objective:

- `L_true`: mean pinball loss in z space at the nine quantile levels, using **training-only observed future labels**.
- `L_KD`: Huber loss (`delta=1`) between student z-quantiles and raw teacher forecasts transformed into the same student z space.
- `L_feature`: cosine distance between teacher block states and training-only linear adapters applied to student states. Adapters are discarded at export.

First80% of updates: `L = L_true + L_KD + 0.2 * I(step % 4 == 0) * L_feature`. This gives the feature term an average coefficient0.05 without storing teacher states. Last20%: `L = L_true + 0.05 * L_KD`, with no feature term. This lets real training labels override teacher mistakes; the capped Huber gradient at final weight0.05 is below the smallest quantile pinball slope0.1. No future test labels are involved.

Map student block j to teacher block `ceil(12*j/L_student)` before training. For eight blocks the mapping is2,3,5,6,8,9,11,12. No layer-map selection from validation failures.

Defaults: AdamW, peak LR3e-4, weight decay0.01 (exclude biases/norm gains),1,000-step warmup for full runs, cosine decay, global gradient-norm clip1.0, effective batch128 with length-bucketed microbatches. Pilot warmup200 steps. Student mixed-precision training is allowed with FP32 master/exported weights; teacher stays FP32. Evaluate/export in FP32. These are fixed initial settings, not claimed optima; change them only as a declared new development experiment, never in response to final-test feedback.

## 8. Milestones and compute budget

### M0 — specification, hardware and honest resident model

Inventory available GPU/VRAM and disk first. The current pinned CPU-only reference environment is not a training-throughput plan. Prefer one supported24–48 GB GPU for the pilot, with an initially bounded approximately100 GB offline storage allowance; measure actual needs before expansion.

Implement PyTorch student + FP32 Rust/WASM graph and artifact exporter. Before long training, verify calculated/exported size, native ordered output, masks, patch boundaries, all profile allocation bounds, and CPU-student versus WASM-student fidelity on separate synthetic inputs.

Implementation fidelity is distinct from teacher approximation. Proposed pointwise port bound, frozen before runs: `abs(y_wasm-y_student) <= 1e-4*(history_scale + abs(y_student-history_loc)) + 8*ulp_f32(y_student)`. Use the explicit zero-scale convention, retain maxima, and reject malformed/nonfinite outputs. This acknowledges FP32 rounding prospectively rather than requiring literal cross-runtime equality or changing tolerances after a failure.

**M0 exit:** the untrained/trivial-checkpoint student fits the allocation envelope and its port is correct. This says nothing about forecast quality. If it does not fit, fix allocation/implementation before spending training compute.

### M1 — bounded pilot

Primary S8-384 first; at most three fixed architecture pilots total. Each gets one initialization seed, the same frozen data recipe and at most3,000 updates /4 GPU-hours, whichever comes first. Total pilot ceiling12 GPU-hours includes teacher work. Use the audited40k pool, or clearly label synthetic-only infrastructure runs if real data is not ready.

Check optimization, task/frequency/profile loss curves, calibration, interval collapse, port parity and memory. Diagnose underfitting versus a broken head/normalizer using internal development, not the final panel. Choose at most one architecture for the full run. If all three fail the engineering budget or show no useful predictive learning, stop and write the failure; do not start an unbounded architecture sweep.

### M2 — full distillation

Only after pilot review and explicit compute approval: chosen architecture, three seeds (22113,22114,22115), at most100,000 updates /48 GPU-hours per seed. Initial full-stage ceiling144 GPU-hours including teacher work. Restart from declared full-run initialization/data policy; do not count a partial run as a completed seed.

Select the checkpoint/seed using internal development only, with memory feasibility first and worst-profile equal-task predictive loss as the selection rule. Publish all seeds, failed runs, teacher-target provenance and elapsed compute. Do not claim a time-to-quality guarantee: throughput and attainable quality are unknown until measured.

### M3 — qualification

Freeze one finalist's source/artifact/dataset/policy hashes. Run official scoring on all eligible windows/items in the declared public campaigns, keeping unmodified/adapted/unsupported tasks distinct; the earlier sampled43-task panel is not final qualification. Then evaluate once on the external promotion panel, with predeclared paired uncertainty estimates and complete failures.

Run local resource sweeps and separately approved Cloudflare hard-limit stress. Verify zero warm weight/teacher requests, bounded initialization/concurrency, repeated-request stability and actual memory behavior. Measure cold and warm costs separately. Do not promote on two timing pairs; retain the three-pair/noise protocol.

### M4 — optional speed optimization, not a RAM rescue

Only if a quality-qualified FP32 student needs more CPU margin: one separately versioned QAT encoder experiment. Simulate the **actual** row-weight and activation quantizers used by the WASM kernel during training. Keep input embedding, normalization and the entire ordered head FP32. No blind INT8 head export or post-hoc rank removal. Requalify quality, calibration, port fidelity and resources independently. The FP32 student remains the control.

## 9. Stop rules and deliverables

- Do not exceed approved pilot/full compute budgets or three architecture candidates without owner extension.
- Stop after three failed attempts at a mechanism; do not tighten against final validation and retry.
- Final-test failure ends that promotion attempt. Exposed evidence becomes discovery; a new family needs fresh independent evidence.
- If the best feasible student misses the near-teacher quality bar, report the gap. Do not rename an approximate score as parity, quietly reduce context/horizon, drop tasks or turn the Worker into a teacher gateway.
- No original teacher fallback, per-request model streaming, forecast caching, ID-based behavior, hidden sorting/clipping or large-model weights in production.

Deliver: frozen data/teacher/training manifests; measured resident FP32 student; training/seed histories; raw ordered-quantile outputs and calibration report; full task ledger; student-port fidelity receipts; actual memory/cold/warm/R2/concurrency evidence; independent evaluation; and an explicit **qualified / rejected / incomplete** conclusion.

**First practical action after approval:** implement and measure the13.26M-parameter FP32 student skeleton before generating a large teacher cache or launching paid training.
