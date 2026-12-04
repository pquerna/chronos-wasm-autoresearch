# Cloudflare Workers Deployment

`workerd.capnp` binds a local read-only disk service (`ARTIFACT_DISK`) for offline inference and benchmarking on loopback (`127.0.0.1:8787`). `wrangler.toml` binds a private Cloudflare R2 bucket as `ARTIFACTS`. Both configurations run the exact same Worker ([`worker/handler.mjs`](../worker/handler.mjs)) and `118.8 KiB` WASM module (`C2EDGE30`). The bucket stores static model weights only — zero warm R2 reads per forecast and zero external inference calls.

## 1. Build the WASM engine and `C2EDGE30` weight artifact

```sh
./scripts/bootstrap.sh   # downloads pinned amazon/chronos-2 checkpoint, packs 88.73 MB C2EDGE30, builds WASM
npm test
```

## 2. Create a private R2 bucket and upload the artifact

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

## Live Cloudflare Edge Verification Summary

Both single-object R2 BYOB streaming and a 120-forecast live edge soak were verified on Cloudflare Workers Paid (`limits.cpu_ms = 30000`) and cleaned up afterward:

- **Worker startup time:** `1–3 ms` (lazy weight load on first `/forecast`; `GET /health` uses `0 B` WASM memory).
- **Single-object R2 cold load (`88.73 MB` BYOB stream + SHA-256 + `finish_weights`):** **`1,029 ms`**, `1` R2 read cold, **`0` R2 reads warm**.
- **Peak WASM linear memory (constant through `8,192 / 1,024`):** **`95,879,168` bytes** (`95.88 MB` / `91.44 MiB`), `38.3 MB` below Cloudflare's empirically measured `128 MiB` (`134.2 MB`) hard wall.
- **Live edge soak:** `120 / 120` HTTP 200 (`0` errors, `0` OOMs, bit-exact `0.0` diff vs local `C2EDGE30`), `261 ms` end-to-end p50 for `512 / 64`, `617 ms` for `512 / 1,024`, `4,813 ms` for `8,192 / 1,024`.

See [`2026-12-04-c2edge30-m2-qualification.md`](results/2026-12-04-c2edge30-m2-qualification.md) for full receipts.
