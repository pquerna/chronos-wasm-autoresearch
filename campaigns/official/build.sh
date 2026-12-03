#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p .cache/official/build
RUSTFLAGS='-C target-feature=+simd128' cargo build --locked --manifest-path engine/Cargo.toml --target wasm32-unknown-unknown --release --features benchmark
cp engine/target/wasm32-unknown-unknown/release/chronos_edge.wasm .cache/official/build/engine.wasm
.cache/venv/bin/python model/pack.py --benchmark
cp worker/generated/artifact.json .cache/official/build/artifact.json
# Return production metadata and engine to the normal P0 artifacts.
.cache/venv/bin/python model/pack.py
npm run build
