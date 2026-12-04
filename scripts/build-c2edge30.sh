#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/build.sh
.cache/venv/bin/python model/pack.py
mkdir -p .cache/c2edge30/build
cp worker/generated/engine.wasm .cache/c2edge30/build/engine.wasm
cp worker/generated/artifact.json .cache/c2edge30/build/artifact.json
echo "Built C2EDGE30 into worker/generated/ and .cache/c2edge30/build/."
