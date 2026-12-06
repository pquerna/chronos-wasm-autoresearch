# Chronos-3 Single-Worker WASM Optimization & Qualification Report

**Date:** 2026-12-06  
**Branch:** `opt/chronos3-single-worker` (targeting `origin/chronos-3` @ `9407a96dab978b957dc38c9201d9b7621ececed9`)  
**Format:** `C3EDGE01` (`c3-mini`, `c3-small-front`, `c3-small-back`) + `C3SHARD1` FP16 Service Binding handoff  
**Checkpoints (unchanged):**
- `amazon/chronos-3-mini` (`5cb6b99d5bc3d8c2817dd54045e683835aba4746`) — `50,243,656` bytes (`50.24 MB`, down `-9.89%` from `55,756,872` bytes)
- `amazon/chronos-3-small` (`807c03969daac1d7048aa2af2b7dadcee11d4747`) — `84,939,952` bytes (front) + `84,390,056` bytes (back)

*(Note: Historical baseline qualification and live Cloudflare Edge receipts at `9407a96` remain preserved intact in [`docs/results/2026-12-05-chronos-3-qualification.md`](2026-12-05-chronos-3-qualification.md).)*

---

## 1. Executive Summary

Across Milestones M1–M6, an iterative `workerd`-benchmarked and quality-gated optimization campaign on `engine/src/chronos3.rs`, `worker/chronos3-handler.mjs`, `model/pack_chronos3.py`, and `scripts/build-chronos3.sh` achieved:

| Metric (`c3-mini`, 1-Worker) | Baseline (`9407a96`) | Optimized (`opt/chronos3-single-worker`) | Delta |
|---|---:|---:|---:|
| **Yardstick `composite_ms`** (`workerd`) | `104.87 ms` | **`68.18 ms`** | **`-34.99%`** |
| **43-Task `fast` Runtime** (268 forecasts, `eval_outer`) | `9.36 s` (`8.86 s` doc ref) | **`6.79 s`** | **`-27.46%`** (`-23.4%` vs doc) |
| **43-Task `accurate` (TTA) Runtime** (268 forecasts) | `47.28 s` (`45.89 s` doc ref) | **`32.04 s`** | **`-32.23%`** (`-30.2%` vs doc) |
| **Long Context `8192/1024`** (`workerd` median) | `685.92 ms` (`687.1 ms` doc) | **`394.40 ms`** | **`-42.50%`** |
| **Long Context `8192/1024+agg`** (`workerd` median) | `703.96 ms` (`708.3 ms` doc) | **`410.61 ms`** | **`-41.67%`** |
| **`engine-c3-mini.wasm`** (raw / gzip) | `181,845 B` (`178 KiB`) | **`137,462 B`** / `50,818 B` gz | **`-24.41%`** |
| **`C3EDGE01` Artifact (`c3-mini`)** | `55,756,872 B` (`55.76 MB`) | **`50,243,656 B`** (`50.24 MB`) | **`-9.89%`** |
| **Peak WASM Linear RAM (`8192/1024+agg`)** | `63,635,456 B` (`63.64 MB`) | **`79,364,096 B`** (`79.36 MB`) | `< 96,000,000 B` (`16.64 MB` headroom) |
| **43-Task SQL Drift vs PyTorch FP32 (`fast` / `accurate`)** | `-0.087%` / `+0.035%` | **`-0.074%`** / **`+0.043%`** | Within `±0.08%` |
| **Strict E2E Suite (Tiers 1–4)** | `201/204` (`3` cap bugs) | **`204/204 PASS`** | Zero cap/ABI/parity bugs |

All optimizations are general-purpose and zero-calibration: no weights, thresholds, or kernels were tuned on the 43-task panel or built-in quality lists.

---

## 2. Before / After Latency (`workerd` Local Benchmarks, `c3-mini`)

Measured in local `workerd` via `.auto/yardstick.py` (`15` short runs / `5` long runs on `c3-mini`, plus `e2e_suite/run_e2e.py` Tier 3 `T3-BENCH-01..06` and `.auto/eval_outer.py` 43-task runs):

| Workload / Shape | Doc Baseline (`9407a96`) | Yardstick Baseline (`9407a96`) | Post-Edit Yardstick (MAD) | Post-Edit E2E Tier 3 | Delta (`Yardstick` vs `9407a96`) |
|---|---:|---:|---:|---:|---:|
| `168 / 64` | `18.2 ms` | `18.43 ms` | **`13.64 ms`** (`0.64`) | `12.90 ms` | **`-25.97%`** |
| `512 / 64` | `31.7 ms` | `31.90 ms` | **`23.01 ms`** (`0.48`) | `23.07 ms` | **`-27.87%`** |
| `512 / 1,024` | `111.1 ms` | `110.55 ms` | **`67.75 ms`** (`0.25`) | `69.60 ms` | **`-38.71%`** |
| `mv 3×128 / 32` | `40.7 ms` | `40.59 ms` | **`27.27 ms`** (`0.11`) | `28.17 ms` | **`-32.82%`** |
| `168 / 64` (`mode: "accurate"`) | — | `109.54 ms` | **`72.91 ms`** (`0.25`) | — | **`-33.43%`** |
| `8,192 / 1,024` | `687.1 ms` | `685.92 ms` | **`394.40 ms`** (`0.37`) | `399.97 ms` | **`-42.50%`** |
| `8,192 / 1,024 + AggHead` | `708.3 ms` | `703.96 ms` | **`410.61 ms`** (`2.71`) | `417.19 ms` | **`-41.67%`** |
| **`composite_ms`** | — | **`104.87 ms`** | **`68.18 ms`** | — | **`-34.99%`** |
| **43-Task `fast` (268 reqs)** | `8.9 s` (`8.86 s`) | `9.36 s` (`eval_outer`) | **`6.79 s`** (`eval_outer`) | `7.99 s` (`T4-S1`) | **`-27.46%`** |
| **43-Task `accurate` (268 reqs)** | `45.9 s` (`45.89 s`) | `47.28 s` (`eval_outer`) | **`32.04 s`** (`eval_outer`) | `31.72 s` (`T4-S2`) | **`-32.23%`** |

*(Unpinned shared-host M5 yardstick runs at `bc9ae92` also recorded `11.90 ms` on `168/64`, `21.34 ms` on `512/64`, and `65.75 ms` `composite_ms`; the table above reports the exact post-edit measurements after M6 Tier 5 hardening.)*

Yardstick synthetic numerical parity (`m6_worker_yardstick.json`):
- `parity_passed = 1`, `parity_max_asinh_diff = 0.046230` (`<= 0.25`), `parity_max_floored_diff = 0.105976` (`<= 1.0`), `0` quantile crossings.

---

## 3. Binary Sizes, Artifact Sizes & Peak WASM Linear Memory (All 3 Variants)

Measured on the final post-edit build (`worker/generated/engine-c3-*.wasm` and `worker/generated/artifact-c3-*.json`):

| Variant | `.wasm` Before (`9407a96`) | `.wasm` After (Raw / Gzip) | `C3EDGE01` `.bin` Before | `C3EDGE01` `.bin` After | Peak RAM (`8192/1024+agg`) | Peak RAM (`MAX_ROW_TOKENS=768`) | Cap (`< 96 MB`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`c3-mini`** | `181,845 B` (`178 KiB`) | **`137,462 B`** (`50,818 B` gz, `-24.4%`) | `55,756,872 B` (`55.76 MB`) | **`50,243,656 B`** (`50.24 MB`, `-9.89%`) | **`79,364,096 B`** (`79.36 MB`) | **`79,364,096 B`** (`8×1408/64+agg`) | PASS |
| **`c3-small-front`** | `128,746 B` (`126 KiB`) | **`86,942 B`** (`34,408 B` gz, `-32.5%`) | `84,939,952 B` (`84.94 MB`) | `84,939,952 B` (unchanged) | **`94,633,984 B`** (`94.63 MB`) | **`94,633,984 B`** (`8×1408/64+agg`) | PASS |
| **`c3-small-back`** | `136,123 B` (`133 KiB`) | **`103,670 B`** (`38,458 B` gz, `-23.8%`) | `84,390,056 B` (`84.39 MB`) | `84,390,056 B` (unchanged) | **`94,175,232 B`** (`94.18 MB`) | **`94,175,232 B`** (`8×1408/64+agg`) | PASS |

Notes on memory and size:
- **`c3-mini` RAM-for-speed expansion (`63.64 MB` -> `79.36 MB`):** During `finish_weights()`, `c3-mini` pre-fuses univariate `GroupSelfAttention` `O@V` as `Q12_G64` `i16` (`+3.25 MB`) and pre-decodes the 4 outer FP16 I/O projections (`input_patch_embedding.{hidden,residual}`, `output_patch_embedding.{output,residual}`) into SIMD-aligned `[OUT/4, IN, 4_out]` FP32 panels (`+15.49 MB` after `IO_INNER_Q8`), while `AggregationHead` `Q6_G64` + `IO_INNER_Q8` save `-5.51 MB` on both `.bin` and linear RAM, yielding `79.36 MB` total (`16.64 MB` below the `96,000,000 B` cap).
- **`c3-small-back` `MAX_ROW_TOKENS=768` fix (`96.47 MB` -> `94.18 MB`):** Computing `SeriesPhase` before `TimeSelfAttention` on `is_very_last && n_rows > 1` eliminated `Scratch::prev_state` (`-2.36 MB` on `c3-small-back`), bringing `c3-small-back` safely below `96,000,000 B` across all `MAX_ROW_TOKENS=768` multivariate shapes.

---

## 4. 43-Task Qualification, OOD & Steering Parity (`eval_outer.py` & E2E Tier 4)

### A. 43-Task Error Reduction vs Chronos-2 (`C2EDGE30`) (`c3-mini`, 268 Forecasts/Mode)

| Mode | Suite | Baseline `9407a96` SQL / MASE | Final SQL / WQL / MASE vs `C2EDGE30` |
|---|---|---:|---:|
| **`fast`** | **All 43** | `-4.91%` / `-10.74%` | **`-4.89%`** / `+0.09%` / **`-10.66%`** |
| **`fast`** | `chronos-benchmark-ii` | `-7.57%` / `-15.31%` | **`-7.55%`** / `-1.51%` / **`-15.21%`** |
| **`fast`** | `fev-bench` | `+0.55%` / `-1.76%` | `+0.53%` / `+1.47%` / **`-1.74%`** |
| **`fast`** | `gift-eval` | `-0.33%` / `-1.97%` | **`-0.31%`** / `+4.20%` / **`-1.94%`** |
| **`accurate`** | **All 43** | `-6.32%` / `-9.15%` | **`-6.31%`** / **`-0.49%`** / **`-9.23%`** |
| **`accurate`** | `chronos-benchmark-ii` | `-9.29%` / `-13.04%` | **`-9.28%`** / **`-2.44%`** / **`-13.16%`** |
| **`accurate`** | `fev-bench` | `-1.42%` / `-2.65%` | **`-1.45%`** / `+1.40%` / **`-2.70%`** |
| **`accurate`** | `gift-eval` | `-0.13%` / `-1.42%` | **`-0.10%`** / `+4.40%` / **`-1.39%`** |

### B. Quantization Drift vs Upstream PyTorch FP32 (`eval_outer.py`, `gate_passed = True`, `Kendall tau_b = 0.9524`)

| Mode | Suite | Geomean SQL (Worst Task) | Geomean WQL (Worst Task) | Geomean MASE (Worst Task) |
|---|---|---:|---:|---:|
| **`fast`** | **All 43** | **`-0.074%`** (`+1.51%` `ercot`) | **`-0.071%`** (`+1.55%` `ercot`) | **`-0.234%`** (`+2.65%` `monash_covid_deaths`) |
| **`fast`** | `chronos-benchmark-ii` | `-0.190%` (`+1.51%` `ercot`) | `-0.188%` (`+1.55%` `ercot`) | `-0.437%` (`+2.65%` `monash_covid_deaths`) |
| **`fast`** | `fev-bench` | `+0.058%` (`+0.58%` `epf_be`) | `+0.047%` (`+0.58%` `epf_be`) | `+0.058%` (`+0.64%` `epf_be`) |
| **`fast`** | `gift-eval` | `+0.201%` (`+0.75%` `bizitobs_service/10S/medium`) | `+0.206%` (`+0.68%`) | `+0.199%` (`+0.91%`) |
| **`accurate`** | **All 43** | **`+0.043%`** (`+1.14%` `bizitobs_service/10S/medium`) | **`+0.022%`** (`+0.98%`) | **`+0.241%`** (`+8.79%` `dominick`) |
| **`accurate`** | `chronos-benchmark-ii` | `+0.003%` (`+0.50%` `monash_tourism_yearly`) | `-0.025%` (`+0.54%`) | `+0.285%` (`+8.79%` `dominick`) |
| **`accurate`** | `fev-bench` | `+0.001%` (`+0.20%` `ETT_15T`) | `+0.009%` (`+0.28%`) | `+0.090%` (`+0.56%`) |
| **`accurate`** | `gift-eval` | `+0.217%` (`+1.14%` `bizitobs_service/10S/medium`) | `+0.185%` (`+0.98%`) | `+0.229%` (`+1.38%`) |

*(Baseline `9407a96` `accurate` vs PyTorch FP32 `dominick` MASE was `+13.35%`; post-optimization improved to `+8.79%`, and `monash_covid_deaths` `accurate` MASE remains `0.000000`.)*

### C. Out-of-Distribution (`promo24`), Workers AI Failover Steering & Mixed Soak (`T4-S3..S6`)

- **24-case OOD Promotion (`T4-S3`):** `24/24` HTTP 200 (`max_lin = 79,364,096 B`), `asinh_mean = 0.00579`, `asinh_max = 0.03182`, `flr_mean = 0.00935`, `flr_max = 0.04822`, `exc_pos = 0`, `exc_pair = 0`, `exc_sev = 0.0`, `SQL geomean = -0.0242%`, `MASE geomean = -0.542%`.
- **Failover Steering (`T4-S4`):** Unsteered `MAE = 56.22` -> Workers AI simulated (`@cf/qwen/qwen3-embedding-0.6b × 95.0`) `MAE = 16.74` (`-70.2%`, `post_mean = 59.07`) -> full-encoder `f16_b64` `MAE = 13.89` (`asinh_mean = 0.0148`). Mock-AI parity vs pre-embedded `embeds`: `max_abs_diff = 0.0`.
- **`8192/1024+agg+103Q` Parity (`T4-S5`):** `val_asinh = 0.0296`, `val_flr = 0.3035`, `agg_asinh = 0.1183`, `agg_flr = 0.2699`, `lin = 79,364,096 B`.
- **Warm 20-Request Mixed Soak (`T4-S6`):** `20/20` OK, `repeat_diff = 0.0`, flat linear RAM (`79,364,096 B` at req 0 and req 19).

---

## 5. R2 `c3-small` Single-Worker Feasibility Confirmation

Re-verified analytically and against empirical `m0_results.json` / `pack_chronos3.py` measurements:
- `amazon/chronos-3-small` contains `155,645,134` parameters (`3.35×` `c3-mini`), plus `~9.4 MB` minimum non-weight WASM linear RAM (buffers, scratch, heap). Fitting `< 96,000,000 B` in a single Worker leaves `<= 86.6 MB` for all weights (`<= 4.45 bpw` gross, `< 4.30 bpw` with runtime headroom).
- In prior empirical probing (`m0_results.json`), even quantizing FFN alone to 4-bit (`Q4a`, `~127 MB` total — still `> 31 MB` above the single-Worker cap) degraded `fev-bench` by `+6.08%` SQL / `+12.73%` MASE (`+40.80%` worst task) and All-43 MASE by `+3.77%` worse than `c3-mini-raw`, while running `3.66×` slower (`22.22 s` vs `6.19 s`).
- Conversely, 2-Worker `c3-small` (`c3-small-front` `94.63 MB` + `c3-small-back` `94.18 MB`) runs cleanly under `96,000,000 B` across `MAX_ROW_TOKENS=768` and benefits from shared `chronos3.rs` / `chronos3-handler.mjs` / `build-chronos3.sh` optimizations. Therefore, **`c3-mini` remains the optimal single-Worker Chronos-3 target**.

---

## 6. Summary of Kept Optimizations (M1–M6) & Rejected Experiments

### Kept Optimizations
1. **M2 Speed Wave A (Transcendentals, RoPE, Head-Major SDPA):**
   - SIMD `fast_exp_neg_x4`, `silu_inplace`, patch-contiguous `softplus_x4`.
   - Precomputed `TimeRoPE` `(cos, sin)` tables + SIMD `apply_rope_vecs`.
   - Head-major compacted `k_heads`/`v_heads` SDPA (`dot4_head64`, split-half `#[inline(never)] softmax_and_accum_v`, `fast_exp_neg_x4`).
2. **M3 Speed Wave B (`Q8_G64`, Single-Pass QKV, `fp16_tile_16`, Zero-Alloc, Quickselect):**
   - Zero-alloc `run_back_stage`, `run_aggregation_head`, `TextPrefix`; `res_buf` add fusion; deduped `sinh`.
   - `O(N)` Hoare quickselect (`select_nth_f32`) replacing 4× `sort_unstable_by` in `compute_frame_features`.
   - Inline branchless `f16_scale_to_f32` and hoisted `x_scales` load in `Q8_G64`.
   - Single-pass QKV (`c3-mini`) + `sdpa_heads_hm_inplace`.
   - 8-op `f16x4_load_to_f32x4`, 16-token `fp16_tile_quads` via `hsum4_f32x4`, OOB-safe SIMD `FrameToken` (`IN=11`).
3. **M4 Speed Wave C (`GroupSelfAttention`, WASM TTA, JS Hot Path, Cap-Parity Fix):**
   - Enforced JS/Rust cap parity (`MAX_ROWS=8`, `MAX_TEXT_SLOTS=42`, `MAX_TOTAL_TEXT_VECS=96`, `MAX_TOKENS=621`, `MAX_ROW_TOKENS=768`), `assertTokenBudget` before `env.AI.run`, `canUpsample` token guard, and 7-buffer `writeFrontInputs` bounds guards (resolving the 3 `9407a96` cap/OOB bugs).
   - Single-pass `parseFloat32Row`, early-exit `applyPostProcessing`, cached `QUANTILE_INDEX_MAP` / `DEFAULT_QUANTILES` / `QUANTILES_103` fast paths.
   - WASM-native `run_forecast_accurate` (`c3-mini`): `repeat_interleave4`, exact `f_in_neg` symmetry reuse, 4× `asinh` dedup, SIMD mirror-avg and 4× downsample.
   - Pre-fused univariate `GroupSelfAttention` `O@V` as `Q12_G64` `i16` (`[-4095, 4095]`) with `f32` scales in `finish_weights()` (`c3-mini`, `f32x4_convert_i32x4` before 4-lane sum).
4. **M5 Size, Memory, Pass 2 Speed & Artifact Compression:**
   - Eliminated `Scratch::prev_state` (`-2.36 MB` `c3-small-back`, `-1.57 MB` `c3-mini`) by computing `SeriesPhase` before `TimeSelfAttention` on `is_very_last && n_rows > 1`; aliased `s.q` onto `s.q_buf`.
   - Replaced `thread_local! { RefCell<State> }` with single-threaded `SyncCell`, heap-allocated `RunMeta`/scratch arrays, selectively de-monomorphized cold/tail kernels + runtime `out_dim` on `q8_mat_prepared`, and integrated Binaryen `wasm-opt -Os` into `scripts/build-chronos3.sh` (`181,845 B` -> `137,462 B` `c3-mini`).
   - Batched multivariate `GroupSelfAttention` across `b_pos <= TILE/n_rows` positions + `n_active == 1` V broadcast; 4-step SIMD `sinh_x4` + branchless `f32x4_max` `cummax`.
   - Zero-copy `c3-mini` WASM result views, precomputed `compileQuantileBrackets`, lazy `future_covariates` write, and narrow `set_quantile_range(lo, hi)` decoding.
   - Pre-decoded outer FP16 I/O projections to `[OUT/4, IN, 4_out]` FP32 (`f32_mat_bias_4out`) in `finish_weights()` (`c3-mini`).
   - `AggregationHead` single-pass QKV + `n_q=3` on layer 2 + 16/8/4-token `q6_tile_quads` (`Q6_G64` on `c3-mini` `AggregationHead`, `-2.47 MB`).
   - `IO_INNER_Q8` (`c3-mini` inner I/O layers `input_patch_embedding.output_layer`, `frame.mlp.output_layer`, `output_patch_embedding.hidden_layer` in `Q8_G64`, `-3.05 MB` artifact and `-11.47 MB` RAM).
5. **M6 Tier 5 Hardening & Regression Coverage:**
   - Clamped scalar `sinh` tail/aggregation calls (`z.clamp(-87.0, 87.0).sinh()`) to match `sinh_x4` `[-87.0, 87.0]` bounds.
   - Captured and reset `s.q_lo`/`s.q_hi` immediately on entry to `run_forecast` and `run_forecast_accurate` (when `st.ready`) so early-failure WASM calls never leak narrow bands.
   - Added Tier 5 regression tests in `tests/chronos3.test.mjs` covering narrow `set_quantile_range` + `applyPostProcessing` parity, direct WASM ABI `set_quantile_range` bounds & early-failure non-leak, non-4-multiple horizons (`1, 5, 17`), `num_steps == 0` aggregation, 2-Worker `c3-small` `MAX_ROW_TOKENS=768` + sparse/null covariates + `accurate` TTA, and exact text cap upper bounds (`42` slots, `96` vecs).

### Rejected / Reverted Experiments (R3 & R4 Enforcement)
| Experiment | Measured Outcome | Rejection Reason |
|---|---|---|
| `Q8_G128` across `c3-mini` `Q8` layers (`49.74 MB`) | `65.93 ms`, `78.91 MB` RAM | **R4 quality failure:** `eval_outer.py` `fast` worst MASE `+5.137%` (`monash_m1_quarterly` `> +5.0%`) |
| `GroupOV` diag-split `Q8_G64` (`H13a`) | `80.53 ms`, `65.86 MB` RAM | **R4 quality failure:** `dominick` MASE `+13.234% > +5.0%` |
| `Cargo.toml` `opt-level = "s"` | `102,652 B` `.wasm`, `81.42 ms` | **R3 speed priority:** `+1.2 ms` CPU-0 pinned slowdown vs `opt-level = 3` |
| Full de-monomorphization + by-value `State` | `85.35 ms`, `176,989 B` `.wasm` | **R3 speed regression** (`+13 ms` `8192/1024`) + `> 64 KiB` stack overflow on `small-front` |
| 2-query / 4-query L1-blocked SDPA `V` accum | `81.93 ms` / `91.13 ms` | L2-resident `148 KB` `v_base` + 1q zero-prob skip faster |
| Pre-expanded FP32 encoder `Q8_G64` scales (`+1.57 MB`) | `85.60 ms`, `69.07 MB` RAM | Doubled scale bandwidth |
| 2-row `Q8_G64` tiling (`0 B` RAM) | `86.73 ms`, `156,197 B` `.wasm` | 16-XMM register pressure caused stack spills |
| `i16` 4-lane unpacked FFN `wo` (`+12.58 MB`) | `71.36 ms`, `94.11 MB` RAM | Slower than `Q8_G64` + `FP32 4-out` (`66.26 ms`) |
| `65 KB` odd-pair `SeriesPhase` LUT | `69.05 ms` (`+4.76 ms` `8192/1024` CPU-0) | Regressed long-context `8192/1024` |
| `norm+silu+quant` `max_abs` fusion | `79.53–79.72 ms` (vs `79.11 ms`) | Slower TurboFan codegen |
| `f16_scale_to_f32` `4-vec` pre-decode / `QUADS=8` | `93.32–100.25 ms` | Register spills in WASM/TurboFan |

---

## 7. Reproduction Commands

From the repository root (`/home/pquerna/work/chronos-wasm-autoresearch`):

```sh
# 1. Build all 3 WASM SIMD128 targets (requires rustup wasm32-unknown-unknown + optional wasm-opt)
npm run build:c3

# 2. Pack deterministic C3EDGE01 artifacts (requires .cache/venv-c3 with torch/safetensors/hf_hub/numpy)
.cache/venv-c3/bin/python model/pack_chronos3.py

# 3. Run unit, ABI, Service Binding, and memory-cap tests (12 Node + 4 Python)
npm test

# 4. Run repository security, wrangler*.toml, memory, and clean-tree checks
bash .auto/checks.sh

# 5. Run local workerd shape benchmark + numerical parity (15 short / 5 long runs)
.cache/venv-c3/bin/python .auto/yardstick.py --port 18790 --runs 15 --long-runs 5

# 6. Run clean-room 43-task (268 forecasts/mode) qualification against C2EDGE30 & PyTorch FP32
.cache/venv-c3/bin/python .auto/eval_outer.py --port 18791 --tag verify --no-append
```
