# Local evaluation v1

## Reference and splits

- Model and official implementation are pinned in [`model/lock.json`](../model/lock.json). The reference uses the official `Chronos2Pipeline.predict_quantiles` on CPU, eager FP32 attention, one Torch thread, one target, one series per call, no covariates, and the native p10/p50/p90 indices. Reference files are checked against [`eval/reference-lock.json`](../eval/reference-lock.json). Reproduction is byte-for-byte on the canonical AMD Ryzen AI Max+ 395, Linux x86-64, Python 3.12.12, PyTorch 2.8.0+cpu environment. FP32 libraries on other hardware may not reproduce the hashes; **do not replace the canonical references to pass a candidate**.
- Development has 48 M4 series and 13 synthetic cases; validation has 96 disjoint M4 series and 13 synthetic cases with different seeds or input shapes. The four M4 groups are hourly, daily, weekly, and monthly. Source ID selection, checkpoints, and file checksums are fixed in `eval/`; actual observations are from the M4 test files, not synthetic labels. These results are not a score for full M4, GIFT-Eval, FEV, or Chronos Benchmark II.
- The synthetic cases exercise non-patch-aligned shapes, constant and zero histories, tiny/large magnitudes, negative values, breaks, noisy and low-variance histories, outliers and intermittency. They measure numerical fidelity and validity, not predictive accuracy. A separate [64-window GIFT-Eval transfer check](../campaigns/README.md) also passed on the released build. Private held-out validation, broader public benchmark coverage, and independent application workloads remain pending. Do not tune on either validation corpus.

## Gates and metrics

- Reject missing, malformed, and nonfinite outputs. Fidelity gates are mean absolute reference error ≤0.20 and worst absolute reference error ≤1.0, in historical standard deviations, **per case**. Zero variance uses the upstream `1e-5` scale. Receipts include mean, p95, and worst error.
- WQL is twice pinball loss summed over series, leads and quantiles, divided by three times the sum of absolute future observations. If the denominator is zero, compare mean unscaled pinball loss instead. MASE uses median forecasts and the M4 frequency-specific seasonal naive scale from each case's observed context (lag one if not enough history). Zero-scale series are counted but excluded from MASE. When a baseline score is zero, any positive increase fails. The RFC's aggregate 2% and per-category 5% relative loss gates apply; every category with at least 12 series is gated. Additional p10–p90 interval coverage error must be ≤2 percentage points, relative to 80% nominal coverage. Calibration, crossings, lead-specific loss and denominators are reported separately.
- The full-request CPU metric sums Linux scheduler run time across local `workerd` threads during sequential HTTP forecasts. It includes request handling and runtime work; it is **not billed Worker CPU**. Per-request medians (three seeded interleaved passes) are averaged with equal shape weights across the fixed 6×5 context/horizon grid. Each shape runs two generated signals and one observed history. CPU affinity, per-request samples, end-to-end latency, runtime/compiler, artifact digests, and quality outputs are recorded in `.cache/receipts/` along with `workerd` logs. Use the same CPU, runtime, and machine for comparisons; release measurements used CPU 8. Repeat incumbent and candidate in alternating runs before claiming small wins.
- Cold numbers include just-in-time model loading, SHA-256 verification and the first forecast after liveness. Liveness excludes process launch from the cold-request figure. Initialization-only CPU, isolated kernel time, deployed startup CPU, and actual isolate memory are **not measured**. The concurrency check sends three valid cold requests to a fresh process and compares their forecasts with the sequential results.
- The engineered memory proxy is measured WASM linear high-water pages plus a 4 MiB allowance for non-linear costs; it gates local iteration at <110 MiB. Linux RSS, anonymous/file-backed pages and process peak are recorded separately. V8, runtime, disk streaming and allocator overhead can be substantially larger than the allowance locally; the proxy is not a limit on total process or isolate memory.

## Current qualified release

C2EDGE26 uses prepacked sparse feed-forward weights and pairs neurons by the cosine similarity of their RMSNorm-weighted expansion rows. Two paired local runs measured **24.89–24.97 ms** warm CPU versus **25.93–25.99 ms** for adjacent-pair C2EDGE26. The adjacent-pair build independently improved warm CPU versus C2EDGE05. Both sparse layouts preserve quantized products, and they produced identical quality receipts across 61 development, 109 disjoint validation, and 64 GIFT-Eval transfer cases. Estimated memory was **97.00 MiB** on validation; actual Cloudflare isolate memory remains unverified.

See the [cosine-pair qualification](results/2026-12-02-sparse-cosine-qualification.json) and the [adjacent-pair qualification](results/2026-12-02-sparse-prepacked-qualification.json).

## Rank-192 group projection candidate

The C2EDGE05 build uses wider SIMD token tiles and rank-192 factors for each singleton group projection. It passed 61 development and 109 disjoint validation cases. In paired runs, full-request CPU was **27.88–27.93 ms** versus **33.15–33.16 ms** for C2EDGE04. Engineered memory was **96.94 MiB**. With bounded weight streaming, paired cold first-request latency was **188–189 ms** versus **310–415 ms**; these are disk-backed workerd runs, not R2 network or Cloudflare cold-start measurements. The validation run's process peaked around **181 MiB RSS**, including runtime and file-backed pages.

Validation WQL changed **+0.260%**, MASE **+0.644%**, and additional interval coverage error **−0.224 percentage points**. See the [paired receipts and local R2 smoke test](results/2026-12-02-low-rank.json).

## Row-scaled int8 candidate

With one weight scale per row, the C2EDGE04 build passed 61 development and 109 disjoint validation cases. In two paired runs its weighted full-request CPU was **33.24–33.26 ms** vs **40.76–40.82 ms** for the preceding release. That is about **18% less local CPU**. Engineered memory was **100.31 MiB** on validation; this does not establish deployment viability. On validation, aggregate WQL changed **+0.031%** and MASE **+0.539%**, and additional interval coverage error was **0.358 percentage points**. See the [paired release receipts](results/2026-12-02-row-int8.json).

## First qualified candidate

See [`results/2026-12-02-p0.json`](results/2026-12-02-p0.json) for release evidence. The C2EDGE02 candidate passed local development (61 cases) and validation (109 cases) gates, including repeated and concurrent cold requests. Its warmed, weighted full-request CPU was **40.65–40.92 ms** across two paired samples, versus **42.89–42.94 ms** for the preceding implementation and **51.21 ms** for the original baseline run. The paired samples are evidence for a local improvement, not a deployment latency claim. The candidate had a **102.81 MiB** engineered memory estimate (including **98.81 MiB** of observed WASM pages), and the validation process peaked at roughly **197 MiB RSS** (including workerd/V8, file-backed pages and streaming). This is a reason to prioritize deployed memory validation, not to claim it fits an isolate.

Validation aggregate WQL changed **−0.054%** and MASE **+0.281%** relative to the frozen FP32 reference. Additional interval coverage error was **0.224 percentage points**. These quality values describe the selected corpus only.

## Research record

- **Keep:** Last encoder block computes only future queries, but uses every context, register, and future key/value. Subsequent operations are token-local in P0. Development score: 48.56 ms versus the 51.21 ms baseline.
- **Keep:** Exact 1–4 token SIMD tiles remove padded dot products without changing arithmetic for real tokens. Development score: 42.92 ms; the one-off cold regression did not constitute a robust finding.
- **Keep and replicate:** Fuse bias-free singleton group V and O into one offline projection, then quantize it. The artifact shrank by 6.96 MiB. The first timed improvement looked close to noise, so it was paired against the preceding candidate before promotion. The first qualification attempt was stopped by a malformed validation checksum before scoring; correcting the transcription to the originally generated digest allowed qualification without changing reference data or gates.

- **Reject:** Using 4-bit weights only in the FFN missed development MASE gates: +2.28% aggregate and +5.54% hourly. No timing was reported.
- **Keep as an unqualified memory alternative:** Feed-forward six-bit weights passed development at 89.31 MiB engineered memory, but their unpack cost increased warm CPU to 51.11 ms. This is not an established CPU winner or deployed result.
- **Keep and replicate:** Using 768-element and then whole-row int8 scales eliminated repeated integer reductions. Whole-row scaling passed the unchanged development and validation gates; the paired shipping decision compares against C2EDGE02, not against the noise-level difference between the two large group sizes.

- **Reject:** A 12-token tile was slower than 8 (33.45 vs 28.85 ms in development); avoid assuming linear scale-up of SIMD register capacity.
- **Keep and replicate:** Rank-192 singleton group projections plus bounded streaming retained local quality. A warm timing repeat was effectively tied with the immediately preceding research variant, so the promotion is against the previous shipped build and includes replicated first-request and memory evidence.
- **Reject at promotion:** Rank-448 SVD on both feed-forward projections reduced development CPU to 23.26–23.32 ms and engineered memory to 82.13 MiB, but failed the disjoint validation fidelity and category MASE gates. It was not shipped; the validation failures must not be used to choose new ranks or layers.

Next work: record initialization and resource accounting separately, increase memory headroom, broaden independent quality evidence, maintain CPU/memory alternatives, establish a local plateau, then validate actual Cloudflare execution. The local plateau and production-validation phases have not been completed.
