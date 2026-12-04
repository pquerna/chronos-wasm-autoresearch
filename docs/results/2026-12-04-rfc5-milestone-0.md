# RFC 0005 Milestone 0: Empirical Ground Truth (Cloudflare Workers 128 MiB Probe + Model Benchmarks)

**Date:** December 4, 2026  
**Outcome:** **M0 Passed — Both empirical blockers resolved in <20 minutes at $0 training cost.**  
**Cleanup status:** Temporary probe Worker `chronos-m0-memprobe` deployed to `workers.dev` only (zero production routes touched), deleted (`cf workers delete --force`), and verified removed.

---

## 1. Empirical Cloudflare Workers Isolate Memory Probe

A temporary Worker (`chronos-m0-memprobe.<account>.workers.dev`, bundling the real 73 KiB compiled `engine.wasm`, 78 KiB total upload) was deployed to a Cloudflare Workers account without modifying any existing Workers or custom domain routes. Every probe call allocated real `WebAssembly.Memory` (or called Rust `engine.wasm`'s `reserve_weights()`), **dirtied every 64-byte cache line with incompressible non-zero xorshift32 bytes** in 128 KiB chunks piped through `crypto.DigestStream('SHA-256')`, parsed an **8,192-float JSON `POST` body**, and serialized a **1,024×9 JSON forecast response (~160 KiB)**.

### Findings

| Probe Phase | Configuration | Result |
|---|---|---|
| **Phase 1 & 2A (WASM wall)** | Standalone `WebAssembly.Memory` (`32 → 134 MB`) + 8,192 JSON + 1,024×9 response | **100% HTTP 200, zero evictions through `134 MB` (`127.8 MiB`)** across 2 warm isolates (`r=1→89`, `r=1→60`) |
| **Phase 2A (Hard wall)** | `136 MB` (`129.7 MiB`) `WebAssembly.Memory` | **100% HTTP 500 (`error code: 1101`)** — exact hard wall at **`128 MiB` (`134,217,728` bytes)** |
| **Phase 2B (+ compiled `engine.wasm`)** | Up to `112 MB` WASM + instantiated `engine.wasm` (`113.12 MB` total WASM) | **100% HTTP 200, zero evictions** (`r=110→111`, `r=75→76`) |
| **Phase 3 (Real Rust `reserve_weights`)** | `engine.wasm` `reserve_weights(80 MB)` (`78.44 MiB` linear) + transient JS allocations up to `48 MB` | **100% HTTP 200, zero evictions** across 26+ consecutive requests (`4f8c91f7` `r=1→26`, `2db5f75e` `r=1→18`) |
| **Phase 4 (Resident JS leak stress)** | `78.44 MiB` Rust WASM + **non-GC'd module-global JS `Uint8Array`** (`16 → 60 MB`) | Frequent isolate evictions (`r=1` cold starts on ~75% of calls) began at **`+32 MB` resident JS (`109.0 MiB` combined)**, confirming ~19–23 MiB V8/runtime overhead inside 128 MiB |
| **Final Soak (Track B target)** | `96 MB` touched WASM + compiled `engine.wasm` + 8,192 JSON + 1,024×9 response (0 resident JS leak) | **10/10 sequential HTTP 200** (warm isolate reuse `r=1→4`) and **6/6 concurrent HTTP 200** (zero OOMs/500s) |

### Calibrated Production Cap

- **Empirical hard WASM ceiling:** `128 MiB` (`134,217,728` bytes).
- **Adopted `WASM_SAFE_CAP`:** **`96,000,000` bytes (`91.6 MiB`)** — leaves **~36.4 MiB** headroom below the 128 MiB wall for V8/JS/R2 streaming/JSON GC, zero observed OOMs or eviction storms under 8,192-ctx sequential and 6-way concurrent soak.
- **Implication:** **BOTH** Track A (`~35–40 MB` WASM linear memory) **AND** Track B (`~82–88 MB` WASM linear memory = 73.6–78.9 MB weights + ~8.9 MB tiled 8,192-ctx scratch) **fit comfortably inside real Cloudflare Workers**!

---

## 2. Empirical Model Benchmarks (Frozen 43-Task Development Panel, 9 Native Deciles)

All models compared directly against pinned **`amazon/chronos-2` (120M) CPU FP32** using identical float32 inputs, `fev` scoring, and nine native deciles `[0.1..0.9]`.

| Candidate | Est. Artifact Size | 8,192-ctx WASM Linear | Chronos-II (27 tasks) SQL / WQL / MASE | fev-bench (8 tasks) SQL / WQL / MASE | GIFT-Eval (8 tasks) SQL / WQL / MASE | Worst Cov. Error Delta | CPU Speed vs 120M FP32 |
|---|---:|---:|---|---|---|---:|---:|
| **A34 (120M LS-INT8 + unfused V,O + FP32 I/O)** | 121.7 MB ❌ | ~150 MB ❌ | `-0.01% / +0.04% / -0.12%` | `-0.09% / -0.11% / -0.15%` | `+0.10% / +0.03% / +0.15%` | `<0.5 pp` | ~2.0× (512) |
| **C2EDGE30 (`79.96 MB` — FP32 bnd + FP16 big I/O + LS-INT8 Attn & fused `O@V` + LS-Q4a_G64 FFN, *0 calib*)** | **79.96 MB ✅** | **~89.0 MB ✅** | **`+0.32% / +0.82% / -1.59%`** | **`-0.25% / -0.17% / -2.26%`** *(max +1.49%)* | **`+0.29% / +0.52% / +0.45%`** *(max +4.66%)* | **`+0.40 pp`** | Tiled SIMD (M1) |
| **Track B-79 (`120M` Q5s FFN + Q6 Attn + fused O@V + FP16 big I/O, *zero calib*)** | **78.9 MB ✅** | **~87.8 MB ✅** | **`-0.36% / -0.61% / -0.93%`** | **`+0.69% / +0.31% / +2.27%`** | **`-0.08% / +0.14% / +0.05%`** | **`+0.38 pp`** | Tiled SIMD |
| **Track B-73 (`120M` Q4a FFN + Q6 Attn + fused O@V + FP16 big I/O, *zero calib*)** | **73.6 MB ✅** | **~82.5 MB ✅** | **`-0.02% / +0.21% / -1.56%`** | **`+0.52% / +0.38% / -1.27%`** | **`+0.53% / +1.05% / +0.87%`** | **`+0.00 pp`** | Tiled SIMD (M1/M2) |
| **Track A (`chronos-2-small` 28M FP32, Amazon pretrained)** | **27.0–31.2 MB ✅** (INT8) | **~35–40 MB ✅** | `+8.90% / +8.62% / +8.80%` *(med +0.17%)* | `+4.16% / -1.44% / +13.98%` *(8192: +9.9/+4.0/+19.0%)* | `-0.51% / +6.66% / +1.36%` *(med -0.83%)* | `+6.77 pp` | **3.75×–4.11×** (FP32 CPU) |

*(Note: Track B-73 and Track B-79 were evaluated in PyTorch FP32-dequantized weight simulation using exact FP16 group scales/zeros and exact `O @ V` fusion — verified `7.90e-07` max relative diff vs unfused `V, O` across all 12 layers. End-to-end WASM SIMD integer-activation qualification follows in M1/M2.)*

---

## 3. Milestone 0 Strategic Verdict & Updated Execution Priority

M0 decisively answered both open questions and inverted two pre-M0 assumptions:

1. **RFC 0004 (13.26M student from scratch) is dead on arrival.** Amazon's own 28M `chronos-2-small` — with >2× the parameters and Amazon's full pretraining corpus — already degrades Chronos-II by `+8.6–8.9%` (and `+6.77 pp` coverage error) and fev-bench by `+4.2–14.0%` (`+9.9–19.0%` at 8,192 context).
2. **Track B (`120M` compressed to 73.6–78.9 MB) is the Flagship Winner — AND IT FITS REAL CLOUDFLARE WORKERS!**
   - Live Cloudflare Workers sustained **96 MB** WASM + compiled `engine.wasm` + 8,192-ctx JSON + 6-way concurrency with zero OOMs (hard wall `128 MiB = 134.2 MB`).
   - Even **without** GPTQ or AWQ calibration, **Track B-73 (`73.6 MB` weights / `~82.5 MB` 8,192-ctx WASM)** already stays within **`-1.56% to +1.05%`** of FP32 120M across all three suites with **`≤0.00 pp`** worse coverage error — beating `chronos-2-small` by a wide margin!
   - One targeted pass of unlabeled-synthetic AWQ/GPTQ (to tighten the single worst-task outliers `+19.4%` on `73mb` / `+20.2%` on `79mb` below 5%) + integer-activation verification in `C2WASM3` puts **full 120M Chronos-2** cleanly inside Cloudflare Workers 128 MiB.
3. **Track A (`autogluon/chronos-2-small`, ~31 MB) remains a valuable fast/ultra-light tier** on the exact same `C2WASM3` engine (~4× faster, ~39 MB WASM, strong on GIFT-Eval), giving users a choice between `chronos-2-base` (flagship accuracy, ~74–79 MB) and `chronos-2-small` (ultra-fast edge, ~27–31 MB).

**Immediate next step (Milestone 1):** Implement the unified `C2WASM3` engine (parameterized header, exact fused `O @ V`, 16-token tiled scratch, tiled FFN `wo`, head-major SIMD attention, on-the-fly `FP16` big I/O, and `Q4a/Q5/Q6_g64` + `LS-INT8` SIMD kernels) and qualify both **Track B (120M, 74–79 MB)** and **Track A (28M, 27–31 MB)** end-to-end in local `workerd` and real Cloudflare Workers.
