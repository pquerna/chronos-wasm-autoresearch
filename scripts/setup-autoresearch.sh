#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .auto
if [[ -e .auto/prompt.md || -e .auto/measure.sh || -e .auto/checks.sh || -e .auto/evaluation-base ]]; then
  printf 'An autoresearch setup already exists. Not overwriting .auto/.\n' >&2
  exit 1
fi
if ! git diff --quiet HEAD -- eval tests scripts docs/rfcs workerd.capnp package-lock.json model/lock.json model/fetch.py model/reference-requirements.txt; then
  printf 'Commit reviewed changes to evaluation sources before initializing the research baseline.\n' >&2
  exit 1
fi
git rev-parse HEAD > .auto/evaluation-base
cp research/prompt.md .auto/prompt.md
cat > .auto/measure.sh <<'MEASURE'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec ./scripts/experiment.sh "$@"
MEASURE
cat > .auto/checks.sh <<'CHECKS'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
read -r baseline < .auto/evaluation-base
protected=(eval tests docs/rfcs workerd.capnp package-lock.json scripts/experiment.sh model/fetch.py model/lock.json model/reference-requirements.txt)
git diff --exit-code "$baseline" -- "${protected[@]}"
if [[ -n $(git ls-files --others --exclude-standard -- "${protected[@]}") ]]; then
  printf 'Untracked protected evaluation files\n' >&2
  exit 1
fi
npm test
CHECKS
chmod +x .auto/measure.sh .auto/checks.sh
printf 'Set CHRONOS_BENCH_CPU to a fixed allowed core. Start Pi autoresearch with the metric weighted_forecast_cpu_ms (lower is better).\n'
