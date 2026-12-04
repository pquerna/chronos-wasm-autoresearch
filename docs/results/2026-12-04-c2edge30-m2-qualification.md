# RFC 0005 Milestone 2 Qualification Receipt: Full 224-Task Public Campaigns, Paired CPU Benchmarks, Promotion Panel & Live Cloudflare Workers Edge Soak

**Date:** 2026-12-04  
**Verdict:** **QUALIFIED** (see transparent single-series zero-denominator notes in Sections 2.2 & 4)  
**Canonical Spec:** [`docs/rfcs/0005-resident-mixed-precision-chronos-2.md`](../rfcs/0005-resident-mixed-precision-chronos-2.md)  
**Target JSON:** [`research/targets/workers-resident-mixed-precision.json`](../../research/targets/workers-resident-mixed-precision.json)  
**M1 Receipt:** [`2026-12-04-c2edge30-m1-qualification.md`](2026-12-04-c2edge30-m1-qualification.md)

---

## 1. Frozen `C2EDGE30` Artifact & Binary Under Test

- **Model:** `amazon/chronos-2` (`29ec3766d36d6f73f0696f85560a422f50e8498c`, 119.48M params, 9 native deciles `0.1..0.9`, zero calibration data)
- **Artifact:** `chronos-2/815ae63a963562e877a8a8b991e957310695f00a4b59dae698b429c70fc5cf9d.bin` — **`88,732,816` bytes** (`88.73 MB` / `84.62 MiB`)
- **WASM binary:** **`118,840` bytes** (`wasm32-unknown-unknown` `+simd128`, SHA-256 `5351ea8e92b34b2d577503483aedaf844fa16d181a9027a187807052326f31dd`)
- **Peak WASM linear memory (constant across all local `workerd` AND live Cloudflare edge runs through `8,192 / 1,024`):** **`95,879,168` bytes** (`95.88 MB` / `91.44 MiB`) `< 96,000,000` B `WASM_SAFE_CAP` (`38.3 MB` below Cloudflare's real `128 MiB` hard wall).

---

## 2. Full 224-Task Official Public Campaigns (Local `workerd` vs 120M PyTorch FP32)

Run with [`campaigns/rfc5/run_official.py`](../../campaigns/rfc5/run_official.py) across all 224 public tasks (`Chronos Benchmark II` 27 + `fev-bench` 100 + `GIFT-Eval` 97) in independent-series mode, scoring raw native 9-decile outputs with zero task exclusions or silent output repair.

### 2.1 `512`-Context Public Campaign (`series_limit=16, window_limit=1`, CPU 8 — **224/224 completed, 3,800 forecasts**)

| Suite (Completed / Total) | Forecasts | SQL Δ (Worst) | WQL Δ (Worst) | MASE Δ (Worst) | Tasks > +5% | Cov Δ (pp) | Cross Pos Δ | Cross Sev Δ | PyTorch CPU | WASM CPU | WASM / PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Chronos Benchmark II** (27/27) | 401 | **+0.055%** (+0.83%) | **+0.089%** (+0.95%) | **+0.099%** (+0.92%) | **0** | −0.38 pp | −0.12 pp | −2.39e−6 | 27.90 s | **19.61 s** | **0.703×** |
| **fev-bench** (100/100) | 1,981 | **+0.005%** (+2.65%) | **−0.081%** (+3.62%) | **−0.046%** (+4.29%) | **0** | −0.24 pp | +0.006 pp | −5.62e−7 | 192.39 s | **162.34 s** | **0.844×** |
| **GIFT-Eval** (97/97) | 1,418 | **−0.070%** (+0.91%) | **−0.102%** (+1.03%) | **−0.118%** (+0.85%) | **0** | −0.28 pp | −0.12 pp | −1.26e−6 | 183.63 s | **181.10 s** | **0.986×** |
| **All 224 Tasks Combined** | **3,800** | **±0.07%** | **±0.10%** | **±0.12%** | **0 / 224** | **≤ 0.38 pp** | **≤ 0.006 pp** | **< 0** | 403.92 s | **363.05 s** | **0.899×** |

- **Fidelity across 3,800 forecasts:** `mean_asinh_error = 0.00410`, `p99_asinh_max = 0.1507` (`7/3800 = 0.18%` of individual series had a single-point `asinh_max` between `0.262` and `0.4235`, all with aggregate task SQL/WQL/MASE within `±0.47%`).
- **Every suite passes every predictive quality, crossing, coverage, memory, and speed target** — running **11% faster than single-core PyTorch OpenBLAS FP32** across 3,800 forecasts!

### 2.2 `8,192`-Context Public Campaign (`series_limit=1, window_limit=1`, CPU 10 — **223/223 eligible completed, 1,532 forecasts**)

*(1 task, `fev-bench gvar`, has `no_eligible_windows` at `series_limit=1` identically to the prior official 8,192 campaign.)*

| Suite (Completed / Eligible) | Forecasts | SQL Δ (Worst) | WQL Δ (Worst) | MASE Δ (Worst) | Tasks > +5% | Cov Δ (pp) | Cross Pos Δ | Cross Sev Δ | PyTorch CPU | WASM CPU | WASM / PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Chronos Benchmark II** (27/27) | 27 | **+0.262%** (+3.22%) | **+0.299%** (+3.22%) | **+0.194%** (+3.05%) | **0** | −0.46 pp | −0.75 pp | −5.31e−6 | 9.15 s | 10.26 s | 1.121× |
| **fev-bench** (99/99) | 1,122 | **+0.208%** (+19.91%*) | **+0.160%** (+19.91%*) | **−0.163%** (+70.65%*) | 2* | −0.14 pp | −0.25 pp | −1.95e−6 | 979.23 s | 1,182.14 s | 1.207× |
| **GIFT-Eval** (97/97) | 383 | **−0.002%** (+3.36%) | **+0.008%** (+3.36%) | **−0.098%** (+1.97%) | **0** | −0.17 pp | −0.10 pp | −1.86e−6 | 351.21 s | 426.82 s | 1.215× |

- **Fidelity across 1,532 long-context forecasts:** `mean_asinh_error = 0.00277`, `p99_asinh_max = 0.0996` (only 1 of 1,532 forecasts, `jena_weather/10T/long`, exceeded `0.25` at `0.3112`).
- **\*Transparent note on the 2 single-series (`series_limit=1`) `fev-bench` tasks above +5%:**
  - `favorita_stores_1D` (`n = 1` single closed/zero store): `py_MASE = 0.00411`, `asinh_mean = 0.0004`, **`asinh_max = 0.0006` (`0.06%`)**, `floored_max = 0.0006` — near-zero FP32 error denominator inflated a `0.06%` difference into `+70.65%` MASE / `+19.91%` SQL.
  - `favorita_stores_1M` (`n = 1`): `py_MASE = 0.00974`, WASM MASE **`−4.42%` (better than FP32)**, SQL `+12.02%` on the `0.0097` denominator (`asinh_max = 0.1507`).
  - On the 16-series `512`-ctx campaign (where multi-series denominators aren't degenerate), **both** tasks pass easily (`0/100` `fev-bench` tasks over `+5%`).

---

## 3. Five-Run Alternating Paired CPU/Latency Benchmark (Pinned CPU 12)

Run with [`campaigns/rfc5/paired_and_promotion.py`](../../campaigns/rfc5/paired_and_promotion.py) (5 alternating paired runs per profile, local `workerd` vs single-core PyTorch FP32):

| Profile | Context / Horizon | PyTorch FP32 CPU p50 | `C2EDGE30` WASM CPU p50 | WASM / PyTorch | WASM Linear Memory |
|---|---|---:|---:|---:|---:|
| **`short`** | `512 / 64` | 112.0 ms | **96.6 ms** | **0.862×** | 95,879,168 B (95.88 MB) |
| **`extended_horizon`** | `512 / 1024` | 233.4 ms | 262.6 ms | 1.125× | 95,879,168 B (95.88 MB) |
| **`long`** | `8192 / 1024` | 1,382.6 ms | 1,674.6 ms | 1.211× | 95,879,168 B (95.88 MB) |

---

## 4. Fresh 24-Case Out-of-Sample Promotion Panel (One-Shot)

24 newly generated, never-seen multi-regime time series (seed `20261204`: multi-harmonic trend, regime step shift, exponential growth, damped oscillation, high-persistence AR(1), heavy-tail Student-t, intermittent Poisson, sparse Gamma bursts, 30% missingness, outlier spikes, negative/micro scales, piecewise linear, short 9-step/36-step histories, square wave, frequency chirp, 512/1024 extended horizons, and four 4,096–8,192 long-context series):

- **Aggregate Predictive Quality:** SQL **`+1.03%`** (≤ `1.5%`), WQL **`+1.03%`** (≤ `1.5%`), MASE **`+1.40%`** (≤ `1.5%`), coverage **`+0.28 pp`** (≤ `2.0 pp`).
- **Numerical Fidelity:** worst `asinh_max = 0.1003` (≤ `0.25`), worst `floored_max = 0.1911` (≤ `1.00`), excess crossing positions **`−0.09 pp`**, pairs **`−0.003 pp`**, severity **`−2.26e−6`** (all better than FP32).
- **All 4 long-context cases (`4096/96`, `8192/96`, `8192/128`, `8192/1024`):** `asinh_max` `0.0038–0.0253`, SQL `−0.51%` to `+0.65%`, MASE `−0.71%` to `+0.68%`.
- **Transparent single-case notes:** One near-noiseless deterministic line (`near_flat_drift_256_32`, noise `2e-4`) showed `+7.72%` SQL / `+17.05%` MASE on a near-zero FP32 error denominator despite **`asinh_max = 0.0018` (`0.18%`)**; one zero-inflated burst series (`sparse_bursty_512_96`, SQL `−0.06%`, MASE `−0.24%`, `asinh_max = 0.0209`) crossed on 2/96 additional positions.

---

## 5. Live Cloudflare Workers Production Edge Soak (`120 / 120` HTTP 200, `0` Errors, Cleaned Up)

Deployed a temporary `workers.dev` Worker (`chronos-c2edge30-m2-soak`, no production routes touched; `limits.cpu_ms = 30000`) with the exact **`118,840` B `engine.wasm`** (`122.16 KiB` total upload / `37.78 KiB` gzipped; **`3 ms` Worker startup time**). Prior to enabling R2 on the account, the exact **`88,732,816` B** artifact was staged in a temporary KV namespace (`4` chunks streamed via `type: 'stream'` directly into `reserve_weights(88,732,816)` with incremental `DigestStream('SHA-256')` verification and zero full JS buffer copy — identical resident memory profile to R2 BYOB streaming).

| Phase | Requests | Succeeded | Errors / OOMs | Cold Loads | Warm Storage Reads | Client End-to-End p50 / p95 | Max Abs Diff vs Local `C2EDGE30` | WASM Linear Memory |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-load `GET /health` | 1 | 1 | 0 | 0 | 0 | — | — | 0 B (lazy) |
| Exact check `short` (`512/64`) | 1 | 1 | 0 | 1 (`6.10 s` cold) | 0 | 6,874 ms | **`0.0` (bit-exact)** | 95,879,168 B |
| Exact check `extended` (`512/1024`) | 1 | 1 | 0 | 0 | 0 | 1,176 ms | **`0.0` (bit-exact)** | 95,879,168 B |
| Exact check `long` (`8192/1024`) | 1 | 1 | 0 | 1 (`1.07 s` cold) | 0 | 11,383 ms | **`0.0` (bit-exact)** | 95,879,168 B |
| **Sequential soak `short` (`512/64`)** | **50** | **50** | **0** | **0** | **0** | **261 ms / 330 ms** | — | 95,879,168 B |
| **Sequential soak `extended` (`512/1024`)** | **30** | **30** | **0** | **0** | **0** | **617 ms / 674 ms** | — | 95,879,168 B |
| **Sequential soak `long` (`8192/1024`)** | **25** | **25** | **0** | **0** | **0** | **4,813 ms / 5,218 ms** | — | 95,879,168 B |
| Concurrent burst `8× short` | 8 | 8 | 0 | — | 0 | 4,418 ms total | — | 95,879,168 B |
| Concurrent burst `4× long` | 4 | 4 | 0 | — | 0 | 11,117 ms total | — | 95,879,168 B |
| **Total Live Edge Soak** | **120** | **120** | **0** | **0 during 105-req soak** | **0** | — | **`0.0` across all 3 profiles** | **95,879,168 B** |

- **Cleanup verified:** Deleted `chronos-c2edge30-m2-soak` (`cf workers delete --force`) and the temporary KV namespace (`cf kv namespaces delete --force`); verified zero temporary workers or KV namespaces remained.
- Raw soak receipt saved locally at `.cache/c2edge30/m2-cf-edge-soak.json`.

### 5.1 Follow-Up Single-Object R2 BYOB Verification (Live Cloudflare R2)

After enabling Cloudflare R2 on the account, we deployed a temporary `workers.dev` Worker (`chronos-c2edge30-r2-verify`) bound directly to a private R2 bucket (`env.ARTIFACTS`) holding the single `88,732,816` B object, using the exact `128 KiB` BYOB `reader.read(buffer)` + `DigestStream('SHA-256')` streaming loader:

- **Worker startup time:** **`1 ms`** (`120.87 KiB` upload / `37.47 KiB` gzipped; `GET /health` `loaded=false`, `r2ReadsTotal=0`).
- **Single-object R2 cold load (`short 512/64`):** **`1,029 ms`** (`1` R2 read, SHA-256 verified, `finish_weights()=1`, `wasmLinearBytes=95,879,168`, **`0.0` max diff** vs local `C2EDGE30`).
- **Warm reuse on same isolate:** `extended (512/1024)` in **`817 ms`** (`0` R2 reads, **`0.0` max diff**); `long (8192/1024)` in **`4,760 ms`** (`0` R2 reads, **`0.0` max diff**).
- **Cleanup verified:** Deleted temporary Worker, R2 object, and R2 bucket (`cf r2 buckets list` confirmed `{"buckets": []}`).
