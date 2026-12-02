#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
printf 'TIMING start build\n'
npm run build
.cache/venv/bin/python model/pack.py
printf 'TIMING end build\n'
printf 'TIMING start evaluation\n'
python3 eval/run.py "$@"
printf 'TIMING end evaluation\n'
