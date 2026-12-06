# Chronos-3 in Cloudflare Workers (WebAssembly SIMD)

**Amazon [Chronos-3](https://huggingface.co/collections/amazon/chronos-3) time-series forecasting compiled into a specialized Rust/WASM SIMD128 engine — supporting univariate, multivariate + known-future covariates, native `sum`/`max`/`min` aggregation, all 103 non-crossing quantiles, and live natural-language text steering via Cloudflare Workers AI (`@cf/qwen/qwen3-embedding-0.6b`).**

No GPUs. No containers. No external inference APIs. Zero 4-bit quantization. Zero calibration data.

Two complementary edge architectures share the same unified Rust/WASM codebase ([`engine/src/chronos3.rs`](engine/src/chronos3.rs)):

1. **Architecture 1 — Single All-in-One Worker (`chronos-3-mini`, 46M):** Fits completely inside **one** 128 MiB Cloudflare Worker (`79.36 MB` peak WASM RAM at `8,192/1,024+agg` — `< 96 MB` cap), runs **`4.0×` faster** than Chronos-2 on local `workerd` `512/64` (`23.0 ms` vs `93.2 ms`; **`394.4 ms`** at `8,192/1,024`), compacts weights to **`50.24 MB`** and `.wasm` to **`134 KiB`** (`50.8 KB` gzip), and cuts error by **-4.89% SQL / -10.66% MASE** over Chronos-2 (**-6.31% SQL** with `"mode": "accurate"` TTA).
2. **Architecture 2 — Two-Worker Sharded Pipeline (`chronos-3-small`, 156M):** Splits the 12-layer 156M checkpoint cleanly across **two** 128 MiB Cloudflare Workers connected via a private **Service Binding** (`C3SHARD1` FP16 handoff, `29–875 KB`), keeping pure `FP16` I/O + `Q8_G64` encoder weights across all 12 layers (`94.63 MB` front / `94.18 MB` back peak RAM across `8,192/1,024+agg` and `MAX_ROW_TOKENS=768`), cutting error by **-6.9% to -9.2% SQL / -16.7% MASE** vs Chronos-2 with **-0.02% to -0.05%** drift from upstream PyTorch FP32, and cutting live cloud failover MAE by **-83.2%** via Workers AI text steering.

*(The Chronos-2 `C2EDGE30` engine remains in [`engine/src/c2edge30.rs`](engine/src/c2edge30.rs) and `worker/c2-index.mjs` for side-by-side comparison.)*

| | Chronos-2 Edge (`120M`, 1 Worker) | **Chronos-3 Mini (`46M`, 1 Worker)** | **Chronos-3 Small (`156M`, 2 Workers)** |
|---|---:|---:|---:|
| **Weight artifact(s)** | 88.7 MB | **50.24 MB** (`50,243,656 B`) | **84.94 MB + 84.39 MB** |
| **Peak WASM RAM (`8,192 / 1,024 + agg`)** | 95.9 MB | **79.36 MB** (`< 96 MB` cap) | **94.63 MB / 94.18 MB** (`< 96 MB` cap) |
| **WASM binary (raw / gz)** | 119 KiB / 38 KiB | **134.2 KiB** (`137,462 B`) / **49.6 KiB** | **84.9 + 101.2 KiB** / **33.6 + 37.6 KiB** |
| **Local `workerd` (`512 / 64` p50)** | 93.2 ms | **23.0 ms** (**4.0× faster**) | shared `chronos3.rs` / JS gains |
| **Local `workerd` (`8,192 / 1,024` p50)** | 1,597.2 ms | **394.4 ms** (**4.0× faster**) | — |
| **43-task runtime (`fast` / `accurate`)** | 21.8 s / — | **6.79 s / 32.04 s** | — |
| **Live Cloudflare Edge (`512 / 64` p50, `2026-12-05` receipt)** | 261 ms | **147 ms** | **329 ms** (`102 ms` back shard) |
| **43-task SQL / MASE vs Chronos-2 (`fast`)** | baseline | **-4.89% / -10.66%** | **-6.93% / -16.71%** |
| **43-task SQL / MASE vs Chronos-2 (`accurate`)** | — | **-6.31% / -9.23%** | **-9.23% / -11.64%** |
| **Drift vs upstream PyTorch FP32 (SQL)** | -0.11% | **-0.074% (`fast`) / +0.043% (`accurate`)** | **-0.05% (`fast`) / -0.02% (`accurate`)** |
| **Live Workers AI failover steering (`2026-12-05`)** | Not supported | **-70.0% MAE** (`56.22 → 16.84`) | **-83.2% MAE** (`56.14 → 9.44`) |
| **Capabilities** | Univariate, 9Q | **Univariate + Multivariate + Covariates + 103Q + AggHead + Text Steering** | **Univariate + Multivariate + Covariates + 103Q + AggHead + Text Steering** |

---

## Results

![Two Chronos-3 Edge Architectures Inside Cloudflare Workers](docs/assets/c3-architectures.svg)

![Memory Footprint and Speed: Chronos-3 vs Chronos-2 Inside Cloudflare Workers](docs/assets/c3-memory-latency.svg)

![43-Task Accuracy: Chronos-3 Beats Chronos-2 With Zero FP32 Quantization Drift](docs/assets/c3-accuracy-vs-c2.svg)

![Live Cloudflare Edge Text Steering via Workers AI](docs/assets/c3-workers-ai-steering.svg)

---

## Key Engineering Choices

1. **Why 2 Workers for `chronos-3-small` instead of 4-bit quantization.**
   Empirical 43-task testing showed that pushing `chronos-3-small` (156M) into one 128 MiB Worker via 4-bit FFN quantization degraded `fev-bench` SQL by `+6.08%` and MASE by `+12.73%` (worst single task `+40.80%`). Splitting the 12-layer encoder cleanly at layer 7 across two Workers connected via a private Cloudflare **Service Binding** keeps pure `FP16` I/O + `Q8_G64` weights everywhere (zero 4-bit!), preserves full multi-row `GroupSelfAttention` + `TextPrefix` + `AggregationHead` + all 103 quantiles, stays under `95.1 MB` per isolate, and matches upstream PyTorch FP32 within **`-0.02%`** geomean SQL (`+0.40%` worst task). *(Larger `chronos-3-base` at 473M requires 192+ MB even at 4-bit stripped and does not fit a 1–2 Worker budget.)*

2. **Native Cloudflare Workers AI text steering without a separate embedder Worker.**
   Chronos-3's text checkpoints expect hidden-state vectors from `Qwen/Qwen3-Embedding-0.6B` (L2 norm `~95–100`). Cloudflare Workers AI hosts `@cf/qwen/qwen3-embedding-0.6b` directly on the platform via `env.AI.run(...)`, returning unit-normalized (`norm = 1.0`) 1024-dim vectors. Rescaling those vectors by `× 95.0` recovers **~92%** of the full GPU text-steering benefit directly inside the Worker (`-83.2%` MAE on Amazon's official cloud failover benchmark on live Cloudflare Edge!) with zero external GPUs or extra embedder deployments. Callers who already compute upstream `last_hidden_state` slots externally can also pass pre-embedded FP16 vectors (`steering.embeds`) for exact upstream parity.

3. **Compile-time static layout & tiled scratch arena.**
   [`engine/src/chronos3.rs`](engine/src/chronos3.rs) compiles three feature-gated WASM SIMD128 targets (`c3-mini`, `c3-small-front`, `c3-small-back`) with compile-time byte offsets verified by `const` assertions, neuron-sorted SiLU FFNs, split `TimeRoPE` (even dim pairs) + `SeriesPhase` (odd dim pairs), streamed `TILE=32` patch embedding + attention, and zero-copy BYOB streaming from Cloudflare R2 (`128 KiB` reused buffer + incremental `crypto.DigestStream('SHA-256')`).

---

## Quickstart (Local `workerd`)

Requires Linux x86-64 (or macOS/ARM64 for local builds), Node.js 22+, Python 3.12, and Rust via `rustup` with `wasm32-unknown-unknown`.

```sh
# 1. Create Python 3.12 venv with Chronos-3 packing deps (torch, safetensors, huggingface_hub, numpy)
python3.12 -m venv .cache/venv-c3
.cache/venv-c3/bin/pip install torch safetensors huggingface_hub numpy

# 2. Download pinned amazon/chronos-3-{mini,small} checkpoints and pack deterministic C3EDGE01 artifacts
npm run pack

# 3. Build all WASM SIMD128 targets and run full unit + integration tests
npm run build
npm test

# 4. Serve locally in workerd:
npm run serve         # Architecture 1: chronos-3-mini (1-Worker) on http://127.0.0.1:8787
npm run serve:small   # Architecture 2: chronos-3-small (2-Worker Service Binding) on http://127.0.0.1:8791
```

---

## HTTP API

Both `chronos-3-mini` (1-Worker) and `chronos-3-small-front` (2-Worker Service Binding) expose the exact same HTTP contract (`GET /health` and `POST /forecast`):

### 1. Univariate Forecast (Drop-In Backwards-Compatible With Chronos-2)

```sh
curl -sS http://127.0.0.1:8787/forecast \
  -H 'Content-Type: application/json' \
  -d '{
    "history": [100, 104, 108, 110, 107, 103, 99, 97, 100, 105, 110, 113],
    "horizon": 12
  }'
```

Returns `{"quantiles": [0.1, ..., 0.9], "values": [[...], ...]}`. Pass `"quantiles": "all"` for all **103** native non-crossing quantiles (`0.001..0.999`), or any ascending subset (e.g. `[0.05, 0.5, 0.95]`). Pass `"mode": "accurate"` to enable Chronos-3 test-time augmentation (`context_upsampling` + `symmetric_averaging`).

### 2. Multivariate + Known-Future Covariates + Native `AggregationHead`

```sh
curl -sS http://127.0.0.1:8787/forecast \
  -H 'Content-Type: application/json' \
  -d '{
    "series": [
      [50, 55, 60, 58, 52, 46, 42, 45],
      [1.0, 0.7, 0.0, -0.7, -1.0, -0.7, 0.0, 0.7]
    ],
    "targets": 1,
    "future_covariates": [null, [1.0, 0.7, 0.0, -0.7]],
    "horizon": 4,
    "aggregation": true
  }'
```

Returns `values` plus `aggregations: { "sum": [...], "max": [...], "min": [...] }` over the requested quantiles.

### 3. Natural-Language Text Steering (Cloudflare Workers AI `@cf/qwen/qwen3-embedding-0.6b`)

```sh
curl -sS https://<your-worker-route>/forecast \
  -H 'Content-Type: application/json' \
  -d '{
    "history": [...],
    "horizon": 576,
    "steering": {
      "statements": [
        {
          "type": "level_shift",
          "sentence": "a temporary negative level shift, occurring at 1152 steps before the forecast window, returning to the previous baseline 144 steps into the forecast window, coming back steadily over 36 steps, with a height about 0.37 of the context range.",
          "episodes": [[-1152, 179]]
        }
      ]
    }
  }'
```

Also accepts a shorthand `{"steering": {"text": "...", "value_hints": [80.0], "floor": 0.0}}` or pre-embedded upstream `Qwen3-Embedding-0.6B` vectors via `{"steering": {"embeds": [{"slots": N, "f16_b64": "..."}], "row_tags": [...], "scale_hints": [...]}}`.

---

## Deploy to Cloudflare Workers + R2 + Workers AI

See [`docs/deployment.md`](docs/deployment.md) for complete setup instructions for both the 1-Worker (`wrangler.toml`) and 2-Worker Service Binding (`wrangler.small-back.toml` + `wrangler.small-front.toml`) deployments.

---

## Documentation & Licenses

- **Cloudflare Workers deployment:** [`docs/deployment.md`](docs/deployment.md)
- **Packed artifact formats (`C3EDGE01` / `C3SHARD1`) & static layouts:** [`docs/model-artifact.md`](docs/model-artifact.md)
- **WASM optimization & before/after benchmark report (2026-12-06):** [`docs/results/2026-12-06-chronos-3-optimization.md`](docs/results/2026-12-06-chronos-3-optimization.md)
- **Baseline qualification & live Cloudflare Edge receipt (2026-12-05):** [`docs/results/2026-12-05-chronos-3-qualification.md`](docs/results/2026-12-05-chronos-3-qualification.md)
- **Licenses:** Code in this repository is licensed under [Apache-2.0](LICENSE). Model weights are not redistributed here; `amazon/chronos-3-mini` and `amazon/chronos-3-small` are Apache-2.0 licensed by Amazon.
