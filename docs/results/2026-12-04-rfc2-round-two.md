# RFC2 round two: development quality recovered; deployment remains unqualified

**Progress:** A35 establishes the first prototype passing every frozen RFC2 development diagnostic. A36–A38 preserve its quality while reducing exact fallback storage. A39–A42 reproduce the raw/compact quality results in two fresh alternating pairs. **Nothing was promoted, pushed to main or deployed.**

[Machine-readable attempts, source/artifact/receipt hashes and paired observations](2026-12-04-rfc2-round-two.json).

## Scope

The unchanged development panel contains 43 public task definitions (27 Chronos Benchmark II, eight fev-bench, eight GIFT), up to two hash-selected items, final windows, a 512-step context cap, independent targets and no covariates/cross-learning. Eight synthetic stress cases include 8,192-step contexts. This is not full official benchmark reproduction or independent validation.

All 20 attempts in this budget round used `experiment_run`. The reference, eligibility, input ledger, scoring, thresholds and protected evaluator hashes stayed unchanged. The 12 initial attempts failed; four engineering variants were retained as research; four fixed-representation replications passed quality but were metric-tie discards, not failures. No failed candidate became a release incumbent.

## What worked

1. **Closed-form encoder scales.** For fixed original INT8 codes, use the checkpoint-only least-squares scalar `<q,w>/<q,q>`. Full-rank singleton V/O and FP32 input/output interfaces remain. A34 passes all frozen checks except the extremely sensitive context=1 case.
2. **General one-patch precision fallback.** For every history of length 1–16, execute the same trained encoder using original FP32 weights, native FP32 activations and original FF neuron order. Longer histories use the unchanged A34 INT8 path. Dispatch uses only public history length; there is no value, ID, case-hash or evaluation-phase recognition. The flag resets on every forecast. This fixes the remaining frozen fidelity failure without excluding or renormalizing it.
3. **Exact storage reduction.** Carry both representations in the diagnostic artifact. A36 uses a lossless FP32 high-word dictionary and untouched low words. A37 reuses a bounded decoded weight row (at most 12 KiB). A38 uses canonical Huffman high-word codes with row offsets. No original fallback float bits are discarded and the per-dot FP32 accumulation order is retained.

The score/fidelity fingerprint is identical across **A35–A42**:

- All frozen development quality checks pass; no failures.
- Maximum suite-level excess crossing rate: **0.006944 percentage points**, within the frozen bounds.
- Worst standardized fidelity deviation: **0.226937**, below 1.0.
- Frozen SQL/WQL/MASE, crossing-severity and coverage checks pass.
- The existing four Node and four Python unit tests pass.

The fingerprints cover retained quality receipts, not stored full forecast arrays. Lossless bit-pattern round-trip checks and preserved arithmetic support the exact-storage design; do not describe this as an independently verified universal bitwise-equivalence proof.

These are **development diagnostic passes**, not independent promotion or resource qualification. The existing legacy forecast qualification campaigns were not rerun on the expanded prototype; ordinary production behavior remains separate and unchanged.

## Resource trade-off

| Prototype | Artifact bytes | Recorded process peak RSS | Measured request CPU total |
| --- | ---: | ---: | ---: |
| A35 original FP32 sideplanes | 518,075,936 | 603.48 MiB | 17.75 s |
| A36 flat lossless dictionary | 476,450,610 | 565.10 MiB | 18.64 s |
| A37 bounded row reuse | 476,450,610 | 567.49 MiB | 18.04 s |
| A38 canonical Huffman | 458,970,628 | 551.23 MiB | 22.97 s |

Each total above covers 268 matched public-task forecasts. CPU includes lazy artifact/model initialization in the first request: it is **not warmed-only CPU** and is not the frozen release CPU promotion workload. RSS is the process peak recorded during public-task requests capped at 512 context; resource responses from the later synthetic 8,192-context stress calls are not retained by this evaluator. Do not extrapolate these observations into complete long-context resource accounting or actual Cloudflare isolate usage.

### Two fresh alternating replications

Order frozen before execution: raw A39, Huffman A40, raw A41, Huffman A42.

| Pair | Raw / Huffman recorded peak RSS | Huffman RSS change | Huffman request-CPU change |
| --- | --- | ---: | ---: |
| A39 / A40 | 605.50 / 549.56 MiB | −9.24% | +29.58% |
| A41 / A42 | 601.11 / 549.43 MiB | −8.60% | +28.64% |

Artifact hashes and quality fingerprints reproduce. There are only **two** fresh pairs, not the three required for a performance claim. Earlier non-predeclared observations are not retroactively counted as a third pair. No confidence interval or speed-win claim is warranted. Huffman has a real CPU cost; the flat representation remains a useful alternative.

The compact prototype still carries roughly 459 MB of weights and records roughly 550 MiB process RSS. It is **not Cloudflare-ready**. A local diagnostic loader allowance is not a relaxation of production memory gates. Further storage/streaming architecture and real isolate/resource qualification remain necessary.

## Failed families closed rather than swept

- RoPE construction and history-normalization dtype alignment did not satisfy the frozen severity rule; no rounding/phase/reduction-order search followed.
- Independent, median-based and adjacent-difference INT8 quantile-head representations failed broad quality/fidelity. No further anchor or scale sweep.
- Integer and IEEE-half residual representations did not qualify; no more planes were selected to manipulate tiny severity signs.
- Fixed orthogonal hidden-basis conversion passed ordinary FP32 equivalence checks, but INT8 failed short-history fidelity, even with FP32 activations and the identical weight artifact. No rotation/seed/block-size search.
- Analytic and fixed unlabeled-synthetic decoder-feature bias correction failed. No future observations or benchmark inputs were used for calibration, and the corpus was not extended to cover failed shapes.

All failures and source references remain in the structured report. The successful path does not weaken the literal severity gate or impose sorted/clipped quantiles.

## Remaining requirements

- Fresh evaluator-controlled promotion evidence outside optimizer access is still absent. Public discovery/development evidence is not independent.
- Additional short-context boundary and application workloads are needed before generalizing beyond the frozen panel; original FP32 weights do not eliminate cross-runtime floating-point differences.
- Preserve production's qualified C2EDGE26 at `199bc16`. Do not ship the huge diagnostic artifact.
- Establish feasible actual memory, initialization, cold/warm latency and CPU for separately declared profiles before promotion; obtain the full required paired evidence.

The reset allowance is consumed: **20/20 new attempts, 42 total in this target**. Source `af18d1f` is the retained compact development prototype, with raw `e4f6e70` and flat `b08c2b4` alternatives. These are research artifacts, not qualified releases.
