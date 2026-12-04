# Cloudflare Workers Deployment

`workerd.capnp` binds a local read-only disk service (`ARTIFACT_DISK`) for offline inference and benchmarking on loopback (`127.0.0.1:8787`). `wrangler.toml` binds a private Cloudflare R2 bucket as `ARTIFACTS`. Both configurations run the exact same Worker ([`worker/handler.mjs`](../worker/handler.mjs)) and `119 KiB` WASM SIMD module. The bucket stores static model weights only — one R2 read on isolate cold start, zero warm R2 reads per forecast, and zero external inference calls.

## 1. Build the WASM Engine and Weight Artifact

```sh
./scripts/bootstrap.sh   # downloads pinned amazon/chronos-2, packs 88.7 MB weights, builds WASM
npm test
```

## 2. Create a Private R2 Bucket and Upload the Artifact

Enable R2 once in the Cloudflare Dashboard, then create a bucket and upload the content-addressed artifact using the exact `key` written to `worker/generated/artifact.json`:

```sh
key=$(node -p 'require("./worker/generated/artifact.json").key')

# Using Cloudflare CLI (cf):
cf r2 buckets create-by-name chronos-2-artifacts
cf r2 buckets objects upload "$key" \
  --bucket-name chronos-2-artifacts \
  --content-type application/octet-stream \
  --file ".cache/artifacts/$key"

# Or using Wrangler:
npx wrangler r2 bucket create chronos-2-artifacts
npx wrangler r2 object put "chronos-2-artifacts/$key" \
  --file ".cache/artifacts/$key" --remote
```

## 3. Deploy the Worker

Configure a route or access policy in [`wrangler.toml`](../wrangler.toml) (public `workers_dev` is disabled by default; keep `[limits] cpu_ms = 30000` for `8,192`-context requests, which requires the Workers Paid plan):

```sh
npx wrangler deploy
```

## Measured Live Edge Behavior

Verified on Cloudflare Workers Paid (`limits.cpu_ms = 30000`) with single-object R2 BYOB streaming:

- **Worker startup:** `1–3 ms` (weights load lazily on the first `/forecast`; `GET /health` allocates `0 B` of WASM memory).
- **Single-object R2 cold load (`88.7 MB` BYOB stream + SHA-256 verification):** **`1,029 ms`**, `1` R2 read cold, **`0` R2 reads warm**.
- **Peak WASM linear memory (constant through `8,192 / 1,024`):** **`95.88 MB`** (`95,879,168` bytes) — `38.3 MB` below Cloudflare's `128 MiB` (`134.2 MB`) hard wall.
- **Warm end-to-end HTTPS latency:** `261 ms` p50 (`330 ms` p95) for `512 / 64`, `617 ms` (`674 ms` p95) for `512 / 1,024`, `4,813 ms` (`5,218 ms` p95) for `8,192 / 1,024`; bit-exact `0.0` diff vs local `workerd` and `0` OOMs across 120 consecutive live edge requests.

See [`docs/results/2026-12-04-c2edge30-m2-qualification.md`](results/2026-12-04-c2edge30-m2-qualification.md) for the full benchmark and soak tables.
