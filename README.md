# chronos-wasm-autoresearch

**Full 120M-parameter [Amazon Chronos-2](https://huggingface.co/amazon/chronos-2) time-series forecasting running completely resident inside a single Cloudflare Worker isolate** — powered by `C2EDGE30`, a zero-generality Rust/WebAssembly SIMD inference engine.

No GPUs. No containers. No external inference APIs. No training or calibration data. Zero warm R2 reads.

| Metric | Measured Result |
|---|---|
| **Model** | `amazon/chronos-2` (`119.48M` params, Apache-2.0, 9 native deciles `0.1–0.9`) |
| **Packed artifact / WASM binary** | `88.73 MB` (`84.62 MiB`) / `118.8 KiB` (`37.5 KiB` gzipped) |
| **Peak WASM linear memory (`8,192 / 1,024`)** | **`95.88 MB`** constant (`38.3 MB` below Cloudflare's `128 MiB` hard wall) |
| **Accuracy across 224 public tasks (`512` ctx, 3,800 forecasts)** | **`±0.12%`** aggregate SQL/WQL/MASE vs PyTorch FP32 (`0 / 224` tasks > `+5%`) |
| **Single-core CPU vs PyTorch OpenBLAS FP32** | **`0.899×`** across 3,800 forecasts (`0.703×` on Chronos-II, `0.844×` on `fev-bench`) |
| **Live Cloudflare Workers edge (`120 / 120` HTTP 200)** | **`1 ms`** startup · **`1.03 s`** R2 cold load · **`261 ms`** p50 (`512/64`) · **`0.0`** bit-exact diff |

---

## Key Outcomes

### Fits Resident Inside Cloudflare Workers' 128 MiB Ceiling

![Cloudflare Workers 128 MiB Memory Envelope](docs/assets/memory-envelope.svg)

### Near-FP32 Quality Across All 224 Public Tasks (`Chronos-II`, `fev-bench`, `GIFT-Eval`)

![Forecast Accuracy Across All 224 Public Tasks](docs/assets/accuracy-224-tasks.svg)

### Faster Than Single-Core PyTorch FP32 & Verified on Live Cloudflare Edge

![Single-Core CPU Speed and Live Cloudflare Workers Edge Latency](docs/assets/speed-and-edge-latency.svg)

---

## Architecture (`C2EDGE30`)

`C2EDGE30` is not a general-purpose ML runtime. Every dimension (`D=768, FF=3072, L=12, H=12, PATCH=16, Q=9`), tensor byte offset, and WASM SIMD inner loop is specialized at compile time to the pinned `amazon/chronos-2` checkpoint (`29ec3766d36d6f73f0696f85560a422f50e8498c`).

![C2EDGE30 Architecture and Resident Memory Map](docs/assets/architecture-c2edge30.svg)

- **Zero 4-bit quantization & zero calibration data:** Tiny I/O boundary heads stay in FP32 (`2.95 MB`), large I/O MLPs use on-the-fly branchless SIMD FP16 (`9.44 MB`), the highest-sensitivity encoder projections (`12×v`, `L0/L1/L11.wi`, `L11.ov`, `L11.wo`) use `Q8_G64` (`15.33 MB`), and the remaining 67 encoder projections use split-plane `Q6_G64` (`low4 + high2`, 3-iteration closed-form LS, `60.82 MB`).
- **Exact weight-space transforms:** Full-rank singleton group attention `O @ V` splits out its 768-element diagonal in FP32 (`36 KB`), and FFN neurons are permuted by ascending `max(|wo[:, j]|)` (`0 B`, `0` cycles) to group outlier columns without altering the FP32 function.
- **Zero-copy R2 BYOB streaming:** Cold isolates stream the single `88.73 MB` R2 object in reusable `128 KiB` BYOB chunks directly into `WebAssembly.Memory` with incremental `SHA-256` verification (`1.03 s` on Cloudflare edge, `0` warm R2 reads).

---

## Quickstart (Local `workerd`)

Requires Linux x86-64 (or macOS/ARM64 for local builds), Node.js 22+, Python 3.12, and Rust via `rustup` with `wasm32-unknown-unknown`.

```sh
./scripts/bootstrap.sh   # one-time: downloads pinned checkpoint, packs 88.73 MB C2EDGE30, builds WASM
npm test                 # runs Worker, ABI, and 8,192/1,024 memory-cap tests
npm run serve            # starts local workerd on http://127.0.0.1:8787
```

Send a forecast request:

```sh
curl -sS http://127.0.0.1:8787/forecast \
  -H 'Content-Type: application/json' \
  -d '{"history":[10,12,11,13,15,14,10,12,11,13,15,14,10,12,11,13,15],"horizon":7}'
```

### HTTP API

- `GET /health` — liveness check (`{"status":"ok"}`); does **not** load model weights (`1 ms` startup).
- `POST /forecast` — accepts `{"history": [...], "horizon": N}` (`application/json`, `≤ 256 KiB`):
  - `history`: **1–8,192** finite float32-representable numbers (`null` supported for missing observations; at least one observed value required).
  - `horizon`: integer in **1–1,024**.
  - Returns `{"quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "values": [[...], ...]}` (raw native checkpoint outputs; no silent post-processing).

---

## Deploy to Cloudflare Workers + R2

Requires a Cloudflare Workers Paid plan (for `[limits] cpu_ms = 30000` on `8,192`-context requests) and R2 enabled on your account.

```sh
# 1. Create a private R2 bucket and upload the packed 88.73 MB artifact
key=$(node -p 'require("./worker/generated/artifact.json").key')
cf r2 buckets create-by-name chronos-2-artifacts
cf r2 buckets objects upload "$key" \
  --bucket-name chronos-2-artifacts \
  --content-type application/octet-stream \
  --file ".cache/artifacts/$key"

# 2. Configure your route / access policy in wrangler.toml, then deploy
npx wrangler deploy
```

See [docs/deployment.md](docs/deployment.md) for Wrangler R2 upload commands and production notes.

---

## Reproducing Benchmarks

```sh
# 43-task + 8-synthetic RFC 0005 qualification suite in local workerd (~75 s)
npm run evaluate

# Full 224-task official public campaigns (Chronos-II + fev-bench + GIFT-Eval)
.cache/venv/bin/python campaigns/rfc5/run_official.py --context 512  --series-limit 16 --window-limit 1 --cpu 8 --output .cache/c2edge30/official-512
.cache/venv/bin/python campaigns/rfc5/run_official.py --context 8192 --series-limit 1  --window-limit 1 --cpu 8 --output .cache/c2edge30/official-8192

# Regenerate README SVG charts
python3 scripts/generate-charts.py
```

---

## Documentation & Receipts

- **Canonical Architecture RFC:** [RFC 0005 — Specialized Resident Mixed-Precision Chronos-2 (`C2EDGE30`)](docs/rfcs/0005-resident-mixed-precision-chronos-2.md)
- **Milestone 2 Full Qualification Receipt (224 tasks + live Cloudflare edge & R2):** [2026-12-04-c2edge30-m2-qualification.md](docs/results/2026-12-04-c2edge30-m2-qualification.md)
- **Milestone 1 Qualification Receipt (43-task + 8-synthetic dev panel):** [2026-12-04-c2edge30-m1-qualification.md](docs/results/2026-12-04-c2edge30-m1-qualification.md)
- **Milestone 0 Empirical Cloudflare Memory Wall & Ablations:** [2026-12-04-rfc5-milestone-0.md](docs/results/2026-12-04-rfc5-milestone-0.md)
- **Binary Artifact Spec:** [docs/model-artifact.md](docs/model-artifact.md) · **Deployment Guide:** [docs/deployment.md](docs/deployment.md)

## License

Apache-2.0 — see [LICENSE](LICENSE). Model weights are not redistributed; `model/fetch.py` downloads the pinned Apache-2.0 `amazon/chronos-2` checkpoint directly from Hugging Face and verifies its SHA-256 digests against [model/lock.json](model/lock.json).
