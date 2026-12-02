# Autoresearch: Chronos-2 P0 on workerd

Optimize `weighted_forecast_cpu_ms` (lower is better): full HTTP forecasts from the pinned Chronos-2 checkpoint in local `workerd`, not native or kernel timings. Run `./.auto/measure.sh` via `experiment_run` on a fixed allowed `CHRONOS_BENCH_CPU`. It emits the primary metric only after development quality and engineered memory gates pass. Read [the protocol](../docs/evaluation.md) and [previous results](../docs/results/2026-12-02-p0.json). Experiments should finish in about five minutes or less.

## Scope

Optimize `engine/`, production inference in `worker/`, and `model/pack.py`. Keep evaluation scripts, input corpus and splits, reference files, metric and threshold definitions, runtime config and dependencies, and P0 contract fixed. Do not use production infrastructure for routine experiments. Validation is for promotion, not tuning. Do not use benchmark-specific computation, reuse precomputed predictions, skip valid shapes, or substitute another forecaster.

## Decisions

Replicate close wins with paired incumbent/candidate samples and keep raw receipts in `.cache/receipts/`. Record hypotheses, provenance, rejection reasons, and changes to cold startup, memory, and fidelity. Keep a viable memory-oriented alternative if it offers a compelling trade-off. Do not interpret process RSS or the linear memory estimate as Cloudflare's isolate memory.

## Prior findings

Final-block query pruning, exact partial SIMD tiles, and offline composition of singleton group attention have been validated locally. Next hypotheses: reduce artifact and loading overhead, study packed mixed precision without considering validation inputs, and reduce redundant activation quantization. Do not declare a production-ready build before a local plateau, broader accuracy evidence, and explicit Phase F validation.
