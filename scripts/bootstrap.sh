#!/usr/bin/env bash
# Networked, one-time setup. Neither the benchmark nor workerd needs credentials.
set -euo pipefail
cd "$(dirname "$0")/.."
python=${PYTHON312:-python3.12}
"$python" -c 'import sys; assert sys.version_info[:2] == (3, 12)'
"$python" -m venv .cache/venv
pip=(.cache/venv/bin/python -m pip)
"${pip[@]}" install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
"${pip[@]}" install -r model/reference-requirements.txt
npm ci --no-audit --no-fund
.cache/venv/bin/python model/fetch.py
.cache/venv/bin/python eval/reference.py all
.cache/venv/bin/python model/pack.py
npm run build
