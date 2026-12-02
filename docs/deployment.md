# Workers packaging and validation

This release is a **local prototype**. `workerd.capnp` binds a read-only disk service for offline benchmarking and listens on loopback. `wrangler.toml` instead binds the private R2 bucket as `ARTIFACTS`. Both configurations run the same Worker and WASM. The bucket holds static weights only; there are no external inference calls. Public routes and preview URLs are disabled in the checked-in Wrangler config.

## Local packaging check

After building the generated WASM and artifact metadata:

```sh
WRANGLER_SEND_METRICS=false npm exec --yes --package=wrangler@4.170.0 -- \
  wrangler deploy --dry-run --outdir .cache/deploy
```

The qualified cosine-paired C2EDGE26 release produced a 78.00 KiB upload bundle (26.74 KiB gzip), excluding the separately distributed weights. In a separate `wrangler dev --local` smoke test with a local R2 object, three simultaneous cold forecasts and three repeated warm forecasts succeeded. Repeat that check with `./scripts/r2-smoke.sh` after bootstrap. Neither check used Cloudflare credentials or deployed the Worker.

## Future production validation (RFC Phase F)

Do not use Cloudflare as an inner-loop benchmark. After the local plateau, revalidate platform limits, create or select a private R2 bucket, and upload the exact generated file to the `key` in `worker/generated/artifact.json`. Update `bucket_name` for that environment. For example, after authenticating Wrangler and confirming the account and private bucket:

```sh
key=$(node -p 'require("./worker/generated/artifact.json").key')
# Only for the separately approved production validation campaign:
npm exec --yes --package=wrangler@4.170.0 -- \
  wrangler r2 object put "chronos-2-artifacts/$key" --file ".cache/artifacts/$key" --remote
```

Use an authenticated, rate-limited validation route, with a documented Worker CPU cap and no unauthenticated public ingress. Deploy only after staging and digest verification. Measure startup CPU, first-request load and steady-state billed CPU separately; exercise fresh and reused isolates, artifact failures, the longest supported requests, interrupted clients and concurrent arrivals. Confirm actual isolate memory use and zero observed OOMs before declaring feasibility. Compare real forecasts with the frozen FP32 reference. A local Linux process or the engineered memory estimate is not a substitute for these checks.
