#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
RUSTFLAGS='-C target-feature=+simd128' cargo build --locked --manifest-path engine/Cargo.toml --target wasm32-unknown-unknown --release
mkdir -p worker/generated
cp engine/target/wasm32-unknown-unknown/release/chronos_edge.wasm worker/generated/engine.wasm
