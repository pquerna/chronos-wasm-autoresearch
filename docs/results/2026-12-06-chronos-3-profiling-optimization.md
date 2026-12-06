# Chronos-3 V8/TurboFan (`workerd`) Profiling & Optimization Report

**Date:** 2026-12-06  
**Merged PR:** [#2](https://github.com/pquerna/chronos-wasm-autoresearch/pull/2) (`perf/c3-mini-workerd` @ `380cf0a` → `chronos-3` @ `3c091b2`, `VICTORY CONFIRMED`)  
**Checkpoints:** `amazon/chronos-3-mini` (`50,243,656` B) & `amazon/chronos-3-small` (`84,939,952` B + `84,390,056` B)

---

## 1. Profiler Methodology (`workerd` + `perf` + V8 `jitdump`)

Instead of relying on black-box timing alone, PR #2 profiled actual **V8 TurboFan** x86-64 codegen inside **`workerd`** using:
- `./node_modules/.bin/workerd serve` with V8 `--perf-prof --perf-prof-unwinding-info`
- Linux `/usr/bin/perf record -F 4000 -k mono` + `perf inject -j` + `perf annotate`
- Binaryen `wasm-dis` to verify global shadow-stack spill (`gsp`) elimination and `relaxed-simd` instruction lowering

### Top Bottlenecks Identified & Eliminated (`d880875` → `380cf0a` / `3c091b2`)

- **TurboFan AVX-VNNI & FMA3 (`+relaxed-simd`):** Confirmed end-to-end `workerd` support for `target-feature=+simd128,+relaxed-simd` and `wasm-opt --enable-relaxed-simd`, emitting **`960` `{vex} vpdpbusd`** (`i32x4.relaxed_dot_i8x16_i7x16_add_s`) and **`1,571` `vfmadd231ps`** (`f32x4.relaxed_madd`) instructions across hot loops.
- **Exact `Q8_BLK4` & `Q12_BLK4` Pre-Expansion in RAM Headroom:** Used `~7.5 MB` of remaining WASM RAM (`79.36 MB → 86.90 MB`, `9.10 MB` below `WASM_SAFE_CAP = 96,000,000 B`) during `finish_weights()` to repack encoder `Q8_G64` weights into contiguous `[K, V, Q]` `Q8_BLK4` (2-plane `u7` + precomputed `SW_*` bias sums) and pre-fuse univariate `GroupSelfAttention` `O@V` as `Q12_BLK4`, eliminating runtime `4 KB` (`0x1000`) L1D set aliasing on `IN=2048` rows and reducing standalone `q8_tile_tail` CPU from **`15.04%` → `0.00%`**.
- **Zero-Spill TurboFan Codegen (`gsp = 0`):** Fixed accumulator register pressure across `q8_blk4_mat::<512>`, `<2048>`, `q12_blk4_half`, `f32_mat_bias_4out::<2048>`, and `softmax_and_accum_v_2q`, reaching **zero hot-loop XMM spills (`gsp = 0`)**.
- **Long-Context SDPA, Batched TTA & Cold Init:** Added paired 2-query compacted `softmax_and_accum_v_2q` + `f32x4.pmax` (`8192/1024+agg` SDPA share `16.13% → 11.40%`), `TILE = 64` + fused `rms_norm_prepare_qt` / `silu_prepare_qt` / `rms_norm_rope_head_copy`, batched `pos + neg` TTA (`BATCH_MULT = 2`), and SIMD `finish_weights()` (`59.56 ms → 31.88 ms`, `-46.5%` in Node 24; `workerd` Liftoff cold-request share `12.40% → 3.88%`).

---

## 2. Profiler Hotspot Breakdown (`d880875` vs. Post-M3 `3c091b2`)

| Kernel / Logical Component | `168/64` | `512/1024` | `8192/1024+agg` | `168/64+acc` | `mv 3×128/32` |
|---|---:|---:|---:|---:|---:|
| **`Q8` Matmul (`512` + `2048` + `tail`)** | `74.30% → 70.89%` | `66.57% → 65.26%` | `57.77% → 55.40%` | `74.25% → 76.03%` | `87.63% → 86.69%` |
| ↳ *Standalone `q8_tile_tail`* | **`15.04% → 0.00%`** | `<0.25% → 0.00%` | `<0.25% → 0.00%` | **`3.82% → 0.00%`** | **`12.74% → 0.00%`** |
| **SDPA Softmax + V (`softmax_and_accum_v*`)** | `0.77% → 0.61%` | `3.25% → 2.12%` | **`16.13% → 11.40%`** | `2.25% → 1.30%` | `0.78% → 0.67%` |
| **Encoder + `SDPA QK^T` + `Q12 GroupOV`** | `6.39% → 9.17%` | `7.56% → 11.20%` | `15.27% → 21.79%` | `7.80% → 8.84%` | `1.20% → 1.73%` |
| **`Back Stage` + `f32_4out` (`OUT_OUT/RES`)** | `9.08% → 10.61%` | `15.44% → 15.54%` | `3.47% → 3.98%` | `9.08% → 8.54%` | `2.45% → 3.36%` |
| **`SiLU` + `QuantTile::prepare*` + `RMSNorm`** | `4.16% → 3.84%` | `4.41% → 3.91%` | `3.49% → 3.51%` | `4.72% → 3.77%` | `3.97% → 3.61%` |
| **`AggregationHead` (`q6_mat_prepared`)** | — | — | `2.67% → 2.96%` | — | — |
| **Non-WASM (JS / JSON / HTTP / OS)** | `~2.0% → 0.05%` | `~2.8% → 0.44%` | `~1.2% → 0.07%` | `~1.9% → 0.06%` | `~3.8% → 0.09%` |

---

## 3. Cumulative Performance Across PR #1 + PR #2 (`c3-mini`, Local `workerd`)

| Workload / Metric | Initial (`9407a96`) | After PR #1 (`d880875`) | **Final PR #2 (`3c091b2`)** | Total Speedup vs. `9407a96` |
|---|---:|---:|---:|---:|
| **`168 / 64`** (median) | `18.43 ms` | `12.39 ms` (`13.64` doc) | **`11.03 ms`** | **`1.67×` (`-40.2%`)** |
| **`512 / 64`** (median) | `31.90 ms` | `21.45 ms` (`23.01` doc) | **`19.69 ms`** | **`1.62×` (`-38.3%`)** |
| **`512 / 1,024`** (median) | `110.55 ms` | `67.58 ms` (`67.75` doc) | **`61.39 ms`** | **`1.80×` (`-44.5%`)** |
| **`mv 3×128 / 32`** (median) | `40.59 ms` | `26.90 ms` (`27.27` doc) | **`23.88 ms`** | **`1.70×` (`-41.2%`)** |
| **`168 / 64` (`mode: "accurate"`)** | `109.54 ms` | `71.99 ms` (`72.91` doc) | **`65.15 ms`** | **`1.68×` (`-40.5%`)** |
| **`8,192 / 1,024`** (median) | `685.92 ms` | `395.40 ms` (`394.40` doc) | **`349.05 ms`** | **`1.97×` (`-49.1%`)** |
| **`8,192 / 1,024 + AggHead`** | `703.96 ms` | `409.86 ms` (`410.61` doc) | **`353.00 ms`** | **`1.99×` (`-49.9%`)** |
| **`composite_ms` (`.auto/yardstick.py`)** | `104.87 ms` | `66.31 ms` (`68.18` doc) | **`59.22 ms`** | **`1.77×` (`-43.5%`)** |
| **43-Task `fast` (268 forecasts)** | `9.36 s` | `6.81 s` (`6.79` doc) | **`5.89 s`** | **`1.59×` (`-37.1%`)** |
| **43-Task `accurate` (268 forecasts)** | `47.28 s` | `30.82 s` (`32.04` doc) | **`28.82 s`** | **`1.64×` (`-39.0%`)** |

---

## 4. Quality, Memory & Security Verification (`3c091b2` / `380cf0a`)

- **43-Task Outer Panel (`.auto/eval_outer.py`, `gate_passed = True`, `Kendall tau_b = 0.9615`):**
  - `fast`: **`-0.073%` SQL** vs. PyTorch FP32 (worst `+1.52%`); **`-4.89%` SQL / `-10.67%` MASE** vs. Chronos-2 (`C2EDGE30`).
  - `accurate` (TTA): **`+0.043%` SQL** vs. PyTorch FP32 (worst `+1.15%`); **`-6.31%` SQL / `-9.24%` MASE** vs. Chronos-2 (`C2EDGE30`).
- **24-Case OOD (`promo24`) & Covariates (`mv 3×128/32`):** `24/24 PASS` (`SQL -0.0276%`, `WQL -0.0276%`, `MASE -0.5522%`); `mv 3×128/32` `asinh_mean = 0.00223`, `asinh_max = 0.00731`.
- **Failover Text Steering (`Qwen3-Embedding-0.6B`):** Unsteered `MAE = 56.22` → WAI-sim (`× 95.0`) **`MAE = 16.74`** (`post_mean = 59.07`, `stmt_vs_emb_diff = 0`) → full encoder `f16_b64` **`MAE = 13.89`** (`asinh_mean = 0.0147`).
- **Peak WASM Linear Memory (`< 96,000,000 B` Across All 3 Targets via `workerd` HTTP):**
  - `c3-mini` (`engine-c3-mini.wasm` `261,133 B`, `.bin` `50,243,656 B`): **`86,900,736 B`** (`9.10 MB` headroom).
  - `c3-small-front` (`engine-c3-small-front.wasm` `103,368 B`): **`94,633,984 B`** (`1.37 MB` headroom).
  - `c3-small-back` (`engine-c3-small-back.wasm` `133,226 B`): **`94,175,232 B`** (`1.82 MB` headroom).
- **Hygiene & Tests:** `.auto/checks.sh` PASS (`12/12` Node + `4/4` Python tests); `workers_dev = false` and `preview_urls = false` across all checked-in `wrangler*.toml` files.
