# RFC 0005 Milestone 1 Qualification Receipt: `C2EDGE30` Specialized WASM SIMD Engine

**Date:** 2026-12-04  
**Verdict:** **PASSED (`passed: true`, 0 failures across all 43 real tasks + all 8 synthetic cases in local `workerd`)**  
**Canonical Spec:** [`docs/rfcs/0005-resident-mixed-precision-chronos-2.md`](../rfcs/0005-resident-mixed-precision-chronos-2.md)  
**Target JSON:** [`research/targets/workers-resident-mixed-precision.json`](../../research/targets/workers-resident-mixed-precision.json)  
**Evaluator:** [`campaigns/rfc5/evaluate.py`](../../campaigns/rfc5/evaluate.py) (pinned CPU 8, local `workerd`)

---

## 1. Frozen Build Identity

| Field | Value |
|---|---|
| Upstream checkpoint | `amazon/chronos-2` (`29ec3766d36d6f73f0696f85560a422f50e8498c`, Apache-2.0) |
| Format | `C2EDGE30` v2 (zero-generality, compile-time static byte offsets, 9 native deciles `0.1..0.9`) |
| Artifact key | `chronos-2/815ae63a963562e877a8a8b991e957310695f00a4b59dae698b429c70fc5cf9d.bin` |
| Artifact size | **`88,732,816` bytes** (`88.73 MB` / `84.62 MiB`) |
| Artifact SHA-256 | `815ae63a963562e877a8a8b991e957310695f00a4b59dae698b429c70fc5cf9d` |
| WASM binary size | **`118,840` bytes** (`wasm32-unknown-unknown`, `+simd128`, `-zstack-size=65536`) |
| WASM binary SHA-256 | `5351ea8e92b34b2d577503483aedaf844fa16d181a9027a187807052326f31dd` |
| Peak WASM linear memory (through `8,192 / 1,024`) | **`95,879,168` bytes** (`95.88 MB` / `91.44 MiB`, constant across all sizes) |
| Empirical `WASM_SAFE_CAP` | `96,000,000` bytes (`38.3 MB` below Cloudflare Workers' real `128 MiB` hard wall) |
| Calibration / training data | **None (`$0` compute, 100% weight-only deterministic export)** |
| Preserved P0 production release | `C2EDGE26` in `worker/generated/` preserved untouched; `npm test` 10/10 passing |

### Exact Compile-Time Specialized Architecture

- **Tiny I/O boundaries (`2.95 MB`):** `input.hidden` (`3072×48`), `input.residual` (`768×48`), `output.output` (`144×3072`), `output.residual` (`144×768`) in exact FP32 (unpadded `48` input width).
- **Large I/O MLPs (`9.44 MB`):** `input.output` (`768×3072`), `output.hidden` (`3072×768`) in IEEE FP16 decoded branchlessly on-the-fly in WASM SIMD (`0` RAM expansion).
- **High-sensitivity encoder matrices (`15.33 MB`):** Symmetric `Q8_G64` (`[-127..+127]`, closed-form LS per 64-element group) on all 12 `time_attn.v` projections (`7.30 MB`), early/final pre-ReLU FFN gates `L0/L1/L11.wi` (`7.30 MB`), and final-layer output projections `L11.ov` + `L11.wo` (`3.04 MB`).
- **Remaining 67 encoder matrices (`60.82 MB`):** Split-plane `Q6_G64` (`low4` + `high2` + `f16` scale = `50 B / 64 weights`, 3-iteration closed-form alternating LS).
- **Zero-cost exact structural transforms:**
  - Exact diagonal split of fused full-rank singleton group attention `O @ V = diag(O @ V) + off_diag(O @ V)` (`diag` kept in FP32, `36 KB` total).
  - Exact FFN neuron permutation ordering `wi` rows and `wo` columns by ascending `max(|wo[:, j]|)` (`0 B`, `0` cycles), clustering outlier `wo` columns into shared 64-element groups.
- **WASM SIMD Execution:**
  - `TILE = 32` micro-batched scratch arena (`~6.4 MB` including compacted active-key head-major `K`/`V`), `16`-token SIMD `Q6`/`Q8` matmul tiles with pure-SIMD `hsum4_i32x4` 4×4 reductions (zero `extract_lane` inside inner loops) and per-4-token-quad sparse ReLU skipping on `wo`.
  - L2-cached head-outer, 4-query batched `Q @ K^T`, zero-spill 2×8-register `probs @ V` accumulation over L1-resident 64-key blocks, and SIMD polynomial `fast_exp_neg_x4`.

---

## 2. End-to-End `workerd` Qualification Results (Pinned CPU 8)

### 2.1 Real Benchmark Suites (43 Tasks — Raw Native 9 Deciles vs 120M PyTorch FP32)

| Suite (Tasks) | SQL Δ (Worst) | WQL Δ (Worst) | MASE Δ (Worst) | Cov Δ (pp) | Cross Pos Δ | Cross Pair Δ | Cross Sev Δ | PyTorch CPU | WASM CPU | WASM / PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Chronos Benchmark II** (27) | **−0.218%** (+0.87%) | **−0.182%** (+0.91%) | **−0.392%** (+1.59%) | −0.57 pp | −0.31 pp | −0.12 pp | +6.21e−7 | 4,230 ms | **3,277 ms** | **0.775×** |
| **fev-bench** (8, incl. 8192) | **−0.069%** (+0.50%) | **−0.292%** (+0.40%) | **−0.531%** (+0.64%) | −0.15 pp | −0.50 pp | −0.07 pp | −3.86e−6 | 16,303 ms | **13,351 ms** | **0.819×** |
| **GIFT-Eval** (8) | **+0.205%** (+1.23%) | **+0.370%** (+2.57%) | **+0.324%** (+2.81%) | +0.42 pp | −0.01 pp | −0.00 pp | −1.72e−7 | 4,175 ms | **3,952 ms** | **0.947×** |
| **Total / Gate** | **≤ +1.5% (task ≤ +5%)** | **≤ +1.5% (task ≤ +5%)** | **≤ +1.5% (task ≤ +5%)** | **≤ ±2.0 pp** | **≤ +0.25 pp** | **≤ +0.25 pp** | **≤ 1.0e−6** | 24,709 ms | **20,580 ms** | **0.833×** |

- **Worst `asinh` error across all 43 real tasks + 8 synthetics:** `0.1694` (gate `≤ 0.25`).
- **Worst scale-floored output error:** `0.2832` (gate `≤ 1.00`).
- **All 3 suites execute faster in single-core `workerd` WASM than single-core PyTorch OpenBLAS FP32 (`0.775×`, `0.819×`, `0.947×`; `0.833×` overall).**

### 2.2 Synthetic Edge & Long-Context Stress Cases (8/8 Passed)

| Synthetic Case | `asinh` mean | `asinh` max (≤0.25) | Floored mean (≤0.20) | Floored max (≤1.00) | Cross Pos Δ (≤+1 pp) | PyTorch CPU | WASM CPU | Ratio | WASM Linear |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero/1/1` | 0.00649 | 0.01406 | 0.12687 | 0.28325 | +0.00 pp | 47.2 ms | 17.0 ms | **0.36×** | 95.88 MB |
| `constant/16/7` | **0.00000** | **0.00000** | **0.00000** | **0.00000** | +0.00 pp | 47.3 ms | 16.6 ms | **0.35×** | 95.88 MB |
| `tiny/17/16` | 0.00416 | 0.02279 | 0.00606 | 0.03050 | +0.00 pp | 40.2 ms | 14.9 ms | **0.37×** | 95.88 MB |
| `large/127/64` | 0.01953 | 0.10383 | 0.02346 | 0.12388 | +0.00 pp | 60.6 ms | 43.0 ms | **0.71×** | 95.88 MB |
| `missing/512/96` | 0.00354 | 0.01373 | 0.00484 | 0.01532 | +0.00 pp | 109.7 ms | 100.9 ms | **0.92×** | 95.88 MB |
| `intermittent/512/720` | 0.00286 | 0.04646 | 0.00289 | 0.04692 | +0.69 pp | 179.1 ms | 203.9 ms | 1.14× | 95.88 MB |
| `wave/8192/1` | 0.00218 | 0.00233 | 0.00359 | 0.00386 | +0.00 pp | 1,129.2 ms | 1,356.4 ms | 1.20× | 95.88 MB |
| `missing/8192/64` | 0.00213 | 0.00604 | 0.00269 | 0.00861 | +0.00 pp | 1,141.5 ms | 1,368.4 ms | 1.20× | 95.88 MB |

---

## 3. Reproducibility Commands

```bash
# Build C2EDGE30 WASM engine + artifact into .cache/c2edge30/build/ (preserves P0 worker/generated/)
bash scripts/build-c2edge30.sh

# Run full unit test suite (P0 + C2EDGE30 8192/1024 memory & ABI checks)
npm test

# Run RFC 0005 prospective end-to-end workerd qualification on CPU 8
.cache/venv/bin/python campaigns/rfc5/evaluate.py --output .cache/c2edge30/eval-v4 --cpu 8
```

---

## 4. Next Steps (Milestone 2)

1. Run complete eligible official campaigns (`Chronos Benchmark II`, `fev-bench`, `GIFT-Eval`) at 512 and 8,192 context with ≥3 alternating paired CPU runs.
2. Stage `C2EDGE30` on an authenticated Cloudflare Worker with real R2 BYOB streaming (requires enabling R2 or provisioning a staging bucket) and verify 100+ repeated forecasts + concurrent load across `short`, `extended_horizon`, and `long` profiles with zero Error 1102 / OOMs and zero warm R2 reads.
3. Run one-shot evaluation on the fresh evaluator-controlled promotion panel prior to any production cutover.
