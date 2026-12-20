#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for feat in c3-mini c3-small-front c3-small-back c3-small-1w c3-small-agg; do
  echo "=== clippy: ${feat} ==="
  RUSTFLAGS='-C target-feature=+simd128,+relaxed-simd' \
    cargo clippy --locked --manifest-path engine/Cargo.toml \
    --target wasm32-unknown-unknown --no-default-features --features "${feat}" \
    -- -D warnings -D clippy::undocumented_unsafe_blocks
done
