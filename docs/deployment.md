# Cloudflare Workers Deployment (Chronos-3)

This repository ships two production Cloudflare Workers architectures sharing one unified Rust/WASM SIMD128 engine ([`engine/src/chronos3.rs`](../engine/src/chronos3.rs)) and Worker handler ([`worker/chronos3-handler.mjs`](../worker/chronos3-handler.mjs)):

- **Architecture 1 (`wrangler.toml`):** Single all-in-one Worker running `amazon/chronos-3-mini` (46M, `50.24 MB` weights, `261,133 B` `.wasm`, `86.90 MB` peak WASM RAM `< 96 MB` cap) with R2 + optional Workers AI (`@cf/qwen/qwen3-embedding-0.6b`).
- **Architecture 2 (`wrangler.small-back.toml` + `wrangler.small-front.toml`):** Two-Worker sharded pipeline running `amazon/chronos-3-small` (156M, `84.94 MB` + `84.39 MB` pure `Q8_G64` weights, `94.63 MB` front / `94.18 MB` back peak RAM `< 96 MB` cap) connected via a private Cloudflare **Service Binding** (`CHRONOS_BACK`).

Local `workerd.capnp` (Architecture 1 on `127.0.0.1:8787`) and `workerd-small.capnp` (Architecture 2 with real local Service Binding on `127.0.0.1:8791`) bind a local read-only disk service (`ARTIFACT_DISK`) for offline testing. Production configs bind a private Cloudflare R2 bucket as `ARTIFACTS` — one R2 read on isolate cold start, zero warm R2 reads per forecast.

---

## 1. Pack Weights and Build WASM Binaries

```sh
npm run pack    # downloads pinned amazon/chronos-3-{mini,small} & packs C3EDGE01 binaries
npm run build   # builds Chronos-2 + all 3 Chronos-3 WASM SIMD128 targets
npm test        # runs Worker, ABI, Service Binding, and 8,192/1,024 memory tests
```

---

## 2. Create a Private R2 Bucket and Upload Artifacts

Enable R2 once in the Cloudflare Dashboard, create a bucket, and upload the content-addressed artifact(s) using the exact `key` written into `worker/generated/artifact-c3-*.json`:

```sh
# Create bucket (using cf CLI)
cf r2 buckets create-by-name chronos-3-artifacts

# Architecture 1 (chronos-3-mini):
key_mini=$(node -p 'require("./worker/generated/artifact-c3-mini.json").key')
cf r2 buckets objects upload "$key_mini" \
  --bucket-name chronos-3-artifacts \
  --content-type application/octet-stream \
  --file ".cache/artifacts/$key_mini"

# Architecture 2 (chronos-3-small front & back shards):
for f in worker/generated/artifact-c3-small-front.json worker/generated/artifact-c3-small-back.json; do
  key=$(node -p "require('./$f').key")
  cf r2 buckets objects upload "$key" \
    --bucket-name chronos-3-artifacts \
    --content-type application/octet-stream \
    --file ".cache/artifacts/$key"
done
```

---

## 3. Deploy

All checked-in Wrangler configs keep `workers_dev = false` and `preview_urls = false` by default so no unauthenticated public endpoint is exposed accidentally. Attach a route or Cloudflare Access policy before enabling public traffic. Keep `[limits] cpu_ms = 30000` (Workers Paid plan) for `8,192`-context and `mode: "accurate"` requests.

### Architecture 1 — Single All-in-One Worker (`chronos-3-mini`)

```sh
npx wrangler deploy -c wrangler.toml
```

### Architecture 2 — Two-Worker Sharded Pipeline (`chronos-3-small`)

Deploy the **private back shard first** (no public trigger needed — only reachable via the Service Binding), then deploy the front shard:

```sh
npx wrangler deploy -c wrangler.small-back.toml
npx wrangler deploy -c wrangler.small-front.toml
```

Both `wrangler.toml` and `wrangler.small-front.toml` include `[ai] binding = "AI"` for native natural-language text steering via `@cf/qwen/qwen3-embedding-0.6b`. If you do not use text steering (or supply pre-embedded `steering.embeds`), the `[ai]` binding is optional and never invoked.

---

## Measured Live Cloudflare Edge Behavior (`2026-12-05` Baseline Receipt)

Verified live on Cloudflare Workers Paid (`limits.cpu_ms = 30000`) at the `9407a96` baseline with single-object R2 BYOB streaming, Service Binding RPC, and live Workers AI (`@cf/qwen/qwen3-embedding-0.6b`). For updated post-optimization local `workerd` latency (`19.7 ms` `512/64`, `349.1 ms` `8192/1024`, `5.89 s` 43-task suite), `.wasm` sizes (`255.0 KiB` raw / `76.2 KiB` gz), `50.24 MB` `c3-mini` artifact, and `86.90 MB` / `94.63 MB` / `94.18 MB` RAM measurements, see [`docs/results/2026-12-06-chronos-3-profiling-optimization.md`](results/2026-12-06-chronos-3-profiling-optimization.md) and [`docs/results/2026-12-06-chronos-3-optimization.md`](results/2026-12-06-chronos-3-optimization.md).

### Architecture 1: `chronos-3-mini` (1 Worker, 46M)

- **Upload / Startup:** `226.0 KiB` (`63.0 KiB` gzip), **`1 ms`** startup (`GET /health` allocates `0 B` of WASM RAM).
- **Cold R2 BYOB stream load (`55.8 MB` + SHA-256 + first `512/64` forecast):** **`1,716 ms`**, `1` cold R2 read, `0` warm R2 reads.
- **Peak WASM linear memory (`8,192 / 1,024 + AggHead`):** **`63.44 MB`** (`70.8 MB` below the `128 MiB` wall).
- **Warm end-to-end HTTPS p50:** **`136 ms`** (`168/64`), **`147 ms`** (`512/64`), **`378 ms`** (`512/1024`), **`1,895 ms`** (`8,192/1,024`), **`176 ms`** (`mv 3×128/32`), **`432 ms`** (`168/64 accurate` TTA).
- **Bit-exact parity vs local `workerd`:** **`0.0`** max abs diff; **`20/20`** consecutive warm soak OK (`0` OOMs).
- **Live Workers AI failover steering:** **`-70.0%` MAE** (`56.22 → 16.84`; `436 ms` Workers AI RTT).

### Architecture 2: `chronos-3-small` (2 Workers via Service Binding, 156M)

- **Upload / Startup:** Front `174.3 KiB` (`51.8 KiB` gz, **`2 ms`**) + Back `181.5 KiB` (`53.1 KiB` gz, **`1 ms`**, private).
- **Cold dual-R2 BYOB stream load (`84.9 + 84.4 MB` + SHA-256 + first `512/64`):** **`4,384 ms`** (`0` warm R2 reads thereafter).
- **Peak WASM linear memory (`8,192 / 1,024 + AggHead`):** **`94.37 MB` front / `95.09 MB` back** (`~39 MB` below the `128 MiB` wall on each isolate).
- **Warm end-to-end HTTPS p50:** **`228 ms`** (`168/64`, `28.7 KB` handoff), **`329 ms`** (`512/64`, `60.3 KB`), **`948 ms`** (`512/1024`, `151.6 KB`), **`6,987 ms`** (`8,192/1,024`, `874.4 KB`), **`412 ms`** (`mv 3×128/32`, `63.2 KB`), **`1,046 ms`** (`168/64 accurate` TTA).
- **Bit-exact parity vs local `workerd`:** **`0.0`** max abs diff; **`20/20`** consecutive warm soak OK (`0` OOMs).
- **Live Workers AI failover steering:** **`-83.2%` MAE** (`56.14 → 9.44`; `485 ms` Workers AI RTT).

See [`docs/results/2026-12-06-chronos-3-profiling-optimization.md`](results/2026-12-06-chronos-3-profiling-optimization.md) (`3c091b2` profiling optimization), [`docs/results/2026-12-06-chronos-3-optimization.md`](results/2026-12-06-chronos-3-optimization.md) (`d880875` round-1 optimization & size reduction), and [`docs/results/2026-12-05-chronos-3-qualification.md`](results/2026-12-05-chronos-3-qualification.md) (`9407a96` live Cloudflare Edge receipt) for full tables.
