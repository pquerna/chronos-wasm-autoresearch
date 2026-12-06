# Chronos in WebAssembly (Cloudflare Workers)

Specialized Rust/WASM SIMD inference engines running Amazon [Chronos](https://huggingface.co/collections/amazon) time-series foundation models resident inside Cloudflare Workers (`128 MiB` isolate memory limit) — zero GPUs, zero containers, zero external inference APIs.

This repository maintains each model generation on its own dedicated branch:

---

## Versioned Branches

### [`chronos-3`](https://github.com/pquerna/chronos-wasm-autoresearch/tree/chronos-3) *(Current — Recommended)*

Full **Amazon Chronos-3** inference on the edge: univariate, multivariate + past/known-future covariates, all 103 non-crossing quantiles (`0.001..0.999`), native `sum`/`max`/`min` aggregation, `"mode": "accurate"` TTA, and natural-language forecast steering via Cloudflare Workers AI (`@cf/qwen/qwen3-embedding-0.6b`).

- **Single Worker (`chronos-3-mini`, 46M) — Profiler-optimized with WASM `+relaxed-simd` (AVX-VNNI / FMA3):**
  - **`50.2 MB`** packed weights · **`86.9 MB`** peak WASM RAM at `8,192 / 1,024 + agg` (`< 96 MB` cap).
  - **`19.7 ms`** (`512 / 64`) and **`349.1 ms`** (`8,192 / 1,024`) in local `workerd` (**`4.6×–4.7×` faster** than Chronos-2); **`5.89 s`** across 43 benchmark windows (`fast`).
  - **`-4.89%` SQL / `-10.67%` MASE** (`fast`) and **`-6.31%` SQL / `-9.24%` MASE** (`accurate`) better than Chronos-2 across 43 tasks (within `-0.07%` / `+0.04%` of PyTorch FP32).
  - Live Workers AI failover steering cuts error **`-70.0%` MAE** (`56.22 → 16.84`; `147 ms` live edge `512/64` baseline).
- **Two-Worker Service Binding (`chronos-3-small`, 156M):**
  - Splits layers `0..6` (`84.9 MB`) and `7..11` (`84.4 MB`) in pure `Q8_G64` across two Workers (`94.6 / 94.2 MB` peak RAM per isolate, zero 4-bit quantization).
  - **`-6.9%` to `-9.2%` SQL / `-16.7%` MASE** vs. Chronos-2 and **`-83.2%` MAE** on live Workers AI failover steering (`329 ms` live edge `512/64` baseline).

---

### [`chronos-2`](https://github.com/pquerna/chronos-wasm-autoresearch/tree/chronos-2) *(v1.0.0 — Original `C2EDGE30` Release)*

Full **120M-parameter Amazon Chronos-2** compiled into a **`119 KiB`** WASM SIMD128 module running univariate inference (`1–8,192` context, `1–1,024` horizon, 9 native deciles) resident inside a single Cloudflare Worker.

- **`88.7 MB`** packed weights (`Q6_G64` / `Q8_G64` + FP16/FP32, diagonal-split `O @ V` fusion, zero 4-bit) · **`95.9 MB`** peak WASM RAM (**`~10×` less RAM** than PyTorch's `959.8 MB` RSS).
- **`1.11×–1.42×` faster** than single-core PyTorch FP32 CPU on `512`-context benchmarks (`93–97 ms` vs. `112.0 ms`); **`261 ms` p50** live Cloudflare Edge HTTPS (`1.03 s` cold R2 BYOB stream, `0` warm R2 reads).
- Within **`±0.12%` SQL / WQL / MASE** of PyTorch FP32 across all **224 public benchmarks** (`chronos-benchmark-ii`, `fev-bench`, `gift-eval`).

---

## License

Code in both [`chronos-3`](https://github.com/pquerna/chronos-wasm-autoresearch/blob/chronos-3/LICENSE) and [`chronos-2`](https://github.com/pquerna/chronos-wasm-autoresearch/blob/chronos-2/LICENSE) is licensed under **Apache-2.0**. Upstream Amazon Chronos weights are Apache-2.0 licensed and not redistributed in this repository.
