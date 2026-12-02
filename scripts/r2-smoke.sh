#!/usr/bin/env bash
# Optional local-only integration check for the real Wrangler R2 binding.
set -euo pipefail
cd "$(dirname "$0")/.."
export WRANGLER_SEND_METRICS=false
wrangler=(npm exec --yes --package=wrangler@4.170.0 -- wrangler)
mkdir -p .cache
scratch=$(mktemp -d .cache/r2-smoke-XXXXXXXX)
pid=
cleanup() {
  if [[ -n $pid ]]; then kill -TERM -- "-$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; fi
  rm -rf -- "$scratch"
}
trap cleanup EXIT
key=$(node -p 'require("./worker/generated/artifact.json").key')
[[ $key =~ ^chronos-2/[0-9a-f]{64}\.bin$ ]]
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
"${wrangler[@]}" r2 object put "chronos-2-artifacts/$key" --file ".cache/artifacts/$key" \
  --local --persist-to "$scratch"
setsid "${wrangler[@]}" dev --local --ip 127.0.0.1 --port "$port" --persist-to "$scratch" \
  > "$scratch/wrangler.log" 2>&1 &
pid=$!
if ! python3 - "$port" <<'PY'
import concurrent.futures
import json
import math
import sys
import time
import urllib.request

url = f'http://127.0.0.1:{int(sys.argv[1])}'
deadline = time.monotonic() + 20
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen(url + '/health', timeout=2) as r:
            assert json.load(r) == {'status': 'ok'}
        break
    except OSError:
        time.sleep(.2)
else:
    raise RuntimeError('Wrangler did not start')

shapes = ((16, 1), (129, 17), (512, 64))

def forecast(shape):
    n, h = shape
    history = [3 + math.sin(j / 3) + j / 80 for j in range(n)]
    req = urllib.request.Request(url + '/forecast',
        data=json.dumps({'history': history, 'horizon': h}).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=20) as r:
        result = json.load(r)
    assert result['quantiles'] == [.1, .5, .9]
    assert len(result['values']) == h
    assert all(len(row) == 3 and all(map(math.isfinite, row)) for row in result['values'])
    return result

with concurrent.futures.ThreadPoolExecutor(3) as pool:
    cold = list(pool.map(forecast, shapes))
assert list(map(forecast, shapes)) == cold
print('Local Wrangler R2 smoke passed (3 concurrent cold, 3 repeated warm)')
PY
then
  tail -n 80 "$scratch/wrangler.log" >&2
  exit 1
fi
