#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p worker/generated

build_target() {
  local feat="$1"
  local out="$2"
  RUSTFLAGS='-C target-feature=+simd128 -C link-arg=-zstack-size=65536' \
    cargo build --locked --manifest-path engine/Cargo.toml \
    --target wasm32-unknown-unknown --release \
    --no-default-features --features "$feat"
  cp engine/target/wasm32-unknown-unknown/release/chronos_edge.wasm "worker/generated/${out}"
  ls -lh "worker/generated/${out}"
}

build_target c3-mini        engine-c3-mini.wasm
build_target c3-small-front engine-c3-small-front.wasm
build_target c3-small-back  engine-c3-small-back.wasm
