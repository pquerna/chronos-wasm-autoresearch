# Chronos-3 Qualification & Live Cloudflare Edge Receipt

**Date:** 2026-12-05
**Format:** `C3EDGE01` (`c3-mini`, `c3-small-front`, `c3-small-back`) + `C3SHARD1` FP16 Service Binding handoff
**Checkpoints:**
- `amazon/chronos-3-mini` (`5cb6b99d5bc3d8c2817dd54045e683835aba4746`) — `55,756,872` bytes
- `amazon/chronos-3-small` (`807c03969daac1d7048aa2af2b7dadcee11d4747`) — `84,939,952` bytes (front) + `84,390,056` bytes (back)

---

## 1. 43-Task Accuracy Qualification (`workerd` HTTP vs Chronos-2 & Upstream PyTorch FP32)

Evaluated across all 43 windows of the frozen multi-suite panel (`chronos-benchmark-ii`: 27, `gift-eval`: 8, `fev-bench`: 7; 268 forecasts per configuration) served end-to-end through `workerd` HTTP (`workerd.capnp`, `workerd-small.capnp`, `workerd-c2.capnp`).

### A. Error Reduction vs Chronos-2 Edge WASM (Lower Is Better)

| Configuration | Runtime (268 reqs) | Peak WASM RAM | All 43 SQL | All 43 WQL | All 43 MASE | `fev-bench` SQL / MASE |
|---|---:|---:|---:|---:|---:|---:|
| `chronos-2` (`C2EDGE30`, 1-Worker) | 21.8 s | 95.88 MB | baseline | baseline | baseline | baseline |
| **`chronos-3-mini` · `fast` (1-Worker)** | **8.9 s** (`2.45×`) | **63.44 MB** | **-4.91%** | +0.08% | **-10.74%** | +0.55% / -1.76% |
| **`chronos-3-mini` · `accurate` (1-Worker TTA)** | 45.9 s | **63.44 MB** | **-6.32%** | **-0.52%** | **-9.15%** | **-1.42% / -2.65%** |
| **`chronos-3-small` · `fast` (2-Worker)** | 28.4 s | **94.37 / 95.09 MB** | **-6.93%** | **-2.54%** | **-16.71%** | **-3.20% / -3.04%** |
| **`chronos-3-small` · `accurate` (2-Worker TTA)** | 165.1 s | **94.37 / 95.09 MB** | **-9.23%** | **-4.87%** | **-11.64%** | **-5.99% / -7.32%** |

### B. Quantization & 2-Worker Sharding Drift vs Upstream PyTorch FP32

| Configuration vs Exact PyTorch FP32 Baseline | Geomean SQL Drift | Worst-Task SQL | Geomean WQL Drift | Geomean MASE Drift |
|---|---:|---:|---:|---:|
| `chronos-2` WASM vs PyTorch FP32 | -0.11% | +1.23% | -0.07% | -0.22% |
| **`chronos-3-mini` (`fast`) vs PyTorch FP32 raw** | **-0.09%** | +1.35% | **-0.08%** | **-0.32%** |
| **`chronos-3-mini` (`accurate`) vs PyTorch FP32 TTA** | **+0.04%** | +1.05% | **-0.00%** | +0.33% |
| **`chronos-3-small` 2-Worker (`fast`) vs PyTorch FP32 raw** | **-0.05%** | **+0.75%** | **-0.03%** | **-0.98%** |
| **`chronos-3-small` 2-Worker (`accurate`) vs PyTorch FP32 TTA** | **-0.02%** | **+0.40%** | **+0.02%** | **-0.27%** |

---

## 2. Paired Warm Latency & Memory (`workerd` Local vs Live Cloudflare Edge)

| Workload | `c2-wasm` local | `c3-mini` local | **`c3-mini` live edge p50** | `c3-small` 2W local | **`c3-small` 2W live edge p50** | Handoff Size |
|---|---:|---:|---:|---:|---:|---:|
| `168 / 64` | 39.6 ms | **18.2 ms** | **135.7 ms** | 65.4 ms | **227.7 ms** (`56 ms` back) | 28.7 KB |
| `512 / 64` | 93.2 ms | **31.7 ms** | **146.9 ms** | 117.0 ms | **328.7 ms** (`102 ms` back) | 60.3 KB |
| `512 / 1,024` | 247.8 ms | **111.1 ms** | **378.2 ms** | 346.4 ms | **947.5 ms** (`559 ms` back) | 151.6 KB |
| `8,192 / 1,024` | 1,597.2 ms | **687.1 ms** | **1,894.6 ms** | 2,325.1 ms | **6,987.0 ms** | 874.4 KB |
| `8,192 / 1,024 + AggHead` | — | **708.3 ms** | **2,674.6 ms** | 2,376.1 ms | **5,681.1 ms** | 875.4 KB |
| `mv 3×128 / 32` (covariates) | — | **40.7 ms** | **175.8 ms** | 158.4 ms | **412.4 ms** (`118 ms` back) | 63.2 KB |
| `168 / 64` (`mode: "accurate"`) | — | — | **431.8 ms** | — | **1,045.6 ms** (`395 ms` back) | 187.3 KB |

- **Bit-exact parity (`workerd` vs live Cloudflare Edge, `512 / 64`):** `0.0` max absolute difference on both `chronos-3-mini` and 2-Worker `chronos-3-small`.
- **Cold R2 BYOB stream + SHA-256 + first `512/64`:** `1,715.8 ms` (`chronos-3-mini`, `55.8 MB`), `4,383.7 ms` (`chronos-3-small` front + back, `169.3 MB` total).
- **Live edge soak (20 consecutive warm requests each):** `20/20` OK on `chronos-3-mini` (max linear `63.96 MB`), `20/20` OK on 2-Worker `chronos-3-small` (max linear `94.37 MB` front / `95.81 MB` back), `0` OOMs.

---

## 3. Live Cloudflare Workers AI Natural-Language Steering (`@cf/qwen/qwen3-embedding-0.6b`)

Tested live on Cloudflare Workers against Amazon's official cloud failover benchmark (5-minute CPU demand: 2,048-step context covering a 4-day outage at `~2 CPU`, 576-step forecast horizon with scheduled recovery at step `+144`, ground-truth post-recovery mean = `79.08`). Workers AI unit-normalized embeddings are rescaled by `× 95.0` inside [`worker/chronos3-handler.mjs`](../../worker/chronos3-handler.mjs).

| Live Cloudflare Edge Deployment | Unsteered MAE (Post-Rec Mean) | **Live Workers AI Steered MAE (Post-Rec Mean)** | **MAE Reduction** | Workers AI RTT | Total Edge Latency |
|---|---:|---:|---:|---:|---:|
| **`chronos-3-mini` (1-Worker)** | 56.22 (1.83) | **16.84 (58.92)** | **-70.0%** | 436.0 ms | 1,464.3 ms |
| **`chronos-3-small` (2-Worker Service Binding)** | 56.14 (1.85) | **9.44 (69.95)** | **-83.2%** | 485.0 ms | 3,982.4 ms |
