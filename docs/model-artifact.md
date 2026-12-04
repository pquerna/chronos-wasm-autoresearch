# Model Artifact Format (`C2EDGE30`)

All weights are deterministically derived from Amazon's [Chronos-2 checkpoint](https://huggingface.co/amazon/chronos-2) (revision `29ec3766d36d6f73f0696f85560a422f50e8498c`, Apache-2.0). The immutable source hashes live in [`model/lock.json`](../model/lock.json); the upstream license is in [`LICENSE`](../LICENSE). This repository does not redistribute checkpoint weights.

`model/pack.py` verifies the upstream SHA-256 digests and writes a content-addressed `.cache/artifacts/chronos-2/<sha256>.bin` plus `worker/generated/artifact.json`. On the pinned checkpoint, **`C2EDGE30` v2** is:

- **Exact size:** `88,732,816` bytes (`88.73 MB` / `84.62 MiB`)
- **SHA-256:** `815ae63a963562e877a8a8b991e957310695f00a4b59dae698b429c70fc5cf9d`
- **Calibration / training data:** None (100% weight-only deterministic export)

The Worker streams the binary once per isolate from R2 in reusable `128 KiB` BYOB chunks directly into `reserve_weights(size)`, verifies length and incremental SHA-256 via `crypto.DigestStream('SHA-256')`, and calls `finish_weights()` with zero full-model JS heap copies.

## Compile-Time Static Layout (`C2EDGE30` v2)

Every tensor starts at a compile-time `const usize` offset verified in [`engine/src/c2edge30.rs`](../engine/src/c2edge30.rs) — zero tensor directory, zero `Vec<Layer>`, zero runtime dtype dispatch:

| Component | Exact Shapes | Precision & Layout | Size |
|---|---|---|---:|
| Header | `b"C2EDGE30"` + `u32(2)` + `u32(0)` | Fixed 16 B | 16 B |
| Tiny I/O boundaries | `input.hidden` (`3072×48`), `input.residual` (`768×48`), `output.output` (`144×3072`), `output.residual` (`144×768`) | **FP32** (exact unpadded `48` width; 9 native deciles `[0.1..0.9]`) | 2.95 MB |
| Large I/O MLPs | `input.output` (`768×3072`), `output.hidden` (`3072×768`) | **IEEE FP16** (branchless on-the-fly SIMD `f16→f32`, 0 RAM expansion) | 9.44 MB |
| Norms, biases, register, `O@V` diagonals | 12×3 RMSNorm + final norm + register + I/O biases + 12× `diag(O@V)` | **FP32** read zero-copy from `&[u8]` | 0.19 MB |
| High-sensitivity encoder projections | All 12 `time_attn.v`, `L0/L1/L11.wi`, `L11.ov_off`, `L11.wo` | **`Q8_G64`** (signed 8-bit `[-127..+127]`, closed-form LS, `f16` scale per 64 weights = `66 B/group`) | 15.33 MB |
| Remaining 67 encoder projections | `q, k, o`, `L0..L10 ov_off`, `L2..L10 wi`, `L0..L10 wo` | **Split-plane `Q6_G64`** (signed 6-bit `[-31..+31]`, 3-iter alternating LS, `f16` scale + `32 B` `low4` + `16 B` `high2` = `50 B/group`) | 60.82 MB |
| **Total `C2EDGE30` Artifact** | **97,505,568 active parameters** | **Zero 4-bit anywhere** | **88.73 MB** |

### Exact Mathematical Structural Transforms (Zero Accuracy Loss in FP32)

1. **Diagonal-split exact full-rank fused `O @ V`:** For univariate series, group attention has 1 active key so softmax is identically `1.0`. The exporter computes exact full-rank `O @ V` in FP64, separates its 768-element diagonal (`~25%` of matrix energy) into FP32 (`36 KB` total), and quantizes only the smooth off-diagonal `O @ V - diag(O @ V)`.
2. **Neuron-sorted FFN (`wi` rows + `wo` columns):** Because `wo @ ReLU(wi @ x)` is invariant to permuting the 3,072 hidden neurons, the exporter sorts neurons by ascending `max(|wo[:, j]|)`. This groups high-magnitude outlier columns of `wo` into shared 64-element blocks without changing the FP32 function, cutting `wo` quantization error by up to 19% at zero byte and zero cycle cost.
3. **Unfolded FP32 RMSNorms & upstream-exact normalization:** RMSNorm weights stay unfolded in FP32 (folding into `wi` amplifies 6.1× channel outliers). Inputs support missing `null`/`NaN` values, finite-observation InstanceNorm + `asinh` scaling, and upstream-exact FP32 `sinh` unscaling without silent quantile sorting.

*(Legacy P0 `C2EDGE26` format remains available via `model/pack.py --legacy-p0` and `cargo build --no-default-features` for historical reproduction of RFC 0001/0002 receipts.)*
