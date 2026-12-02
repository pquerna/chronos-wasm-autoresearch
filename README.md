# chronos-wasm-autoresearch

Amazon Chronos-2 forecasting in a single Worker, using a model-specific, single-threaded WebAssembly SIMD engine. The Worker runs inference itself; it only fetches weights from storage.

**Status:** P0 works in local `workerd`. The published results are local, not proof of Cloudflare memory limits, billed CPU, or cold start. No production deployment or browser support yet. See [RFC 0001](docs/rfcs/0001-chronos-2-edge-inference.md) and the [local evidence](docs/evaluation.md#current-qualified-candidate).

## Run locally

On Linux x86-64, install Node.js 22+, Python 3.12, and Rust via `rustup`. The one-time bootstrap downloads the pinned checkpoint (478 MB), M4 inputs, and build dependencies. Use the documented canonical host for byte-for-byte reference validation.

```sh
./scripts/bootstrap.sh
npm test
npm run serve
```

```sh
curl -sS http://127.0.0.1:8787/forecast \
  -H 'Content-Type: application/json' \
  -d '{"history":[10,12,11,13,15,14,10,12,11,13,15,14,10,12,11,13,15],"horizon":7}'
```

`POST /forecast` accepts one regularly sampled series of **16–512** finite float32-representable observations and an integer horizon of **1–64**. The response contains `quantiles: [0.1, 0.5, 0.9]` and one row of `values` per forecast step in that quantile order. It rejects missing values and unknown fields. It does not sort, post-correct, or otherwise substitute quantile outputs. `GET /health` checks liveness without loading weights.

## Reproduce and extend

```sh
npm run evaluate -- --cpu 8   # one allowed Linux CPU; use the same one for comparisons
npm run qualify -- --cpu 8    # disjoint quality validation; not for tuning
./scripts/setup-autoresearch.sh
```

See the [evaluation protocol](docs/evaluation.md), [artifact format and provenance](docs/model-artifact.md), and [deployment checklist](docs/deployment.md). Apache-2.0; see [LICENSE](LICENSE).
