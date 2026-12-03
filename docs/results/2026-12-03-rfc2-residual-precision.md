# RFC2 continuation: checkpoint-only residual precision

**Outcome: A22 remains rejected solely by the frozen crossing-severity rule. No gates changed, no candidate promoted, no deployment.**

Source references, model/WASM/receipt hashes and failures: [structured results](2026-12-03-rfc2-residual-precision.json). Both attempts evaluated the complete unchanged development panel: 43 public task definitions and eight synthetic cases. This is not independent promotion evidence.

## Method

A21 represents every original encoder matrix using two per-row INT8 residual components; A22 uses three. Components and scales are computed from checkpoint weights only. Each new component quantizes the remaining checkpoint reconstruction residual. All encoder layers follow the same rule; no ranks, thresholds or layer lists are selected using forecasts or future observations.

Both preserve the original full-rank group V/O projections, original FP32 input/output embeddings, FP32 arithmetic, native output heads, input eligibility, scoring and all thresholds. Neither sorts or repairs predictions.

This is a representation-accuracy probe: reconstructed weights are **materialized as FP32** in the diagnostic artifact. It does not implement compact multi-plane runtime storage and establishes no inference-memory or speed improvement.

## Results

| Frozen development gate | A21: two components | A22: three components |
| --- | --- | --- |
| Per-task and suite SQL/WQL/MASE | Pass | Pass |
| Coverage | Pass | Pass |
| Crossing-count limits | Pass | Pass |
| Maximum standardized fidelity error (limit 1.0) | 3.6239624 — fail | 0.0774860 — pass |
| Exact-zero additional crossing severity | Fail | Fail |
| Qualified / promoted | No | No |

A22's only failures are suite-mean standardized severity increases:

- Chronos Benchmark II: `2.8853974e-10`.
- fev-bench: `7.68962484e-10`.
- GIFT: `6.15845585e-11`.

These small positive values are still failures under the literal frozen rule. The zero-floored excess-crossing objective is zero, but **no primary metric was emitted**, because other required gates failed. The experiment tool therefore records failed attempts, not successful zero-valued incumbents.

The lower fidelity error is agreement with one pinned FP32 implementation, not proof of greater forecasting accuracy or a numerically superior model. No accumulation-order search was used to manipulate the severity signs.

## Interpretation and remaining boundary

A22 demonstrates that a uniform, checkpoint-only residual representation can pass the ordinary development fidelity/loss/count/coverage checks, including the short-history stress case, without case-specific routing. It does not resolve the literal severity requirement. As the preceding all-FP32 diagnostic also fails that rule at numerical scale, further attempts must not silently reinterpret it as passed or choose rounding procedures just to reverse its sign.

Both additional attempts were explicitly authorized by the owner's continuation requests. The extended 22-attempt budget is now consumed. A prospective protocol review remains necessary for any numerical uncertainty allowance; old failures must not be retroactively accepted. A fresh evaluator-controlled panel and real resource qualification remain prerequisites for promotion.
