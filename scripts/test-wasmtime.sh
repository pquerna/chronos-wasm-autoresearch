#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v wasmtime >/dev/null 2>&1; then
  echo "error: wasmtime not found in PATH" >&2
  exit 1
fi

for feat in c3-mini c3-small-front c3-small-back c3-small-1w c3-small-agg; do
  echo "=== wasmtime canary + Ephyra tests: ${feat} ==="
  CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime" \
    RUSTFLAGS='-C target-feature=+simd128,+relaxed-simd' \
    cargo test --locked --lib --manifest-path engine/Cargo.toml \
    --target wasm32-wasip1 --no-default-features --features "${feat}"
done
