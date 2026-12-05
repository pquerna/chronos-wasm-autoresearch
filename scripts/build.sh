#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
RUSTFLAGS='-C target-feature=+simd128 -C link-arg=-zstack-size=65536' \
  cargo build --locked --manifest-path engine/Cargo.toml --target wasm32-unknown-unknown --release \
  --no-default-features --features c2edge30
mkdir -p worker/generated
cp engine/target/wasm32-unknown-unknown/release/chronos_edge.wasm worker/generated/engine.wasm
bash scripts/build-chronos3.sh
