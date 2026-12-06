# Model Artifacts & Static Memory Layouts (`C3EDGE01` & `C3SHARD1`)

All Chronos-3 weights are deterministically derived from Amazon's Apache-2.0 checkpoints pinned in [`model/lock-chronos3.json`](../model/lock-chronos3.json) — this repository does not redistribute model weights:

- **`amazon/chronos-3-mini`** — revision `5cb6b99d5bc3d8c2817dd54045e683835aba4746` (`46M` params, `6L / D=512 / FF=2048 / H=8`)
- **`amazon/chronos-3-small`** — revision `807c03969daac1d7048aa2af2b7dadcee11d4747` (`156M` params, `12L / D=768 / FF=3072 / H=12`)

[`model/pack_chronos3.py`](../model/pack_chronos3.py) verifies source SHA-256 digests and deterministically packs three content-addressed `.cache/artifacts/chronos-3/<sha256>.bin` binaries plus metadata in `worker/generated/artifact-c3-*.json` (zero calibration data):

| Variant | Target Feature | Exact Bytes | Size | SHA-256 |
|---|---|---:|---:|---|
| `mini` (all-in-one) | `c3-mini` | `50,243,656` | **50.24 MB** | `d31929034ce9d5433f7f84d54825f3dc6d3c088ad25cfc619f4890dfb2f7131b` |
| `small-front` (layers `0..6`) | `c3-small-front` | `84,939,952` | **84.94 MB** | `646a5ccb80aacea46aee4deb889742fd309fa82e66f51c4fa2dfb2ab9837c805` |
| `small-back` (layers `7..11` + heads) | `c3-small-back` | `84,390,056` | **84.39 MB** | `162aa22cf651d80b724313b3931f880df5c3a147396265a8e43963748a4eb252` |

---

## `C3EDGE01` Compile-Time Static Layout

Every tensor offset in [`engine/src/chronos3.rs`](../engine/src/chronos3.rs) is a compile-time `const usize` verified by `const _: () = assert!(TOTAL_BYTES == EXPECTED_BYTES)` — zero tensor tables, zero runtime dtype dispatch, zero per-layer allocations:

- **Header (`16 B`):** `b"C3EDGE01"` + `u32(variant_id)` (`1=mini`, `2=small-front`, `3=small-back`) + `u32(0)`.
- **I/O MLPs (`input_patch_embedding`, `frame.mlp`, `output_patch_embedding` for all 103 quantiles):**
  - Outer projections (`input_patch_embedding.{hidden,residual}`, `frame.mlp.{hidden,residual}`, `output_patch_embedding.{output,residual}`): **IEEE FP16** weights + **FP32** biases; on `c3-mini`, the 4 hottest outer projections (`input_patch_embedding.{hidden,residual}` and `output_patch_embedding.{output,residual}`) are pre-decoded during `finish_weights()` into SIMD-aligned `[OUT/4, IN, 4_out]` **FP32** tiles (`f32_mat_bias_4out`).
  - Inner projections (`input_patch_embedding.output_layer`, `frame.mlp.output_layer`, `output_patch_embedding.hidden_layer`): **`Q8_G64`** on `c3-mini` (`ioInnerQ8: true`), **IEEE FP16** on `c3-small` (`ioInnerQ8: false`).
- **Text Conditioning (`TextPrefix.projector`, `FrameToken`, `row_tags[11]`, `sentinel`):** **`Q8_G64`** projector + **FP32** frame/tag/sentinel vectors/biases, resident in `mini` and `small-front`.
- **Encoder Transformer Blocks (all 6 layers in `mini`; layers `0..6` in `small-front`, `7..11` in `small-back`):**
  - Pure **`Q8_G64`** (signed 8-bit `[-127..+127]`, closed-form LS, `f16` scale per 64 weights = `66 B/group`) across every `TimeSelfAttention` (`q, k, v, o`), `GroupSelfAttention` (`q, k, v, o`), and neuron-sorted SiLU `FeedForward` (`wi, wo`) — **zero 4-bit quantization anywhere**. On `c3-mini`, `finish_weights()` repacks all encoder matrices and fused `Q12` univariate `GroupSelfAttention` `O@V` (`[-4095, 4095]`) weights into contiguous 4-column `Q8_BLK4` / `Q12_BLK4` tiles aligned for WASM `+relaxed-simd` (`vpdpbusd`) while keeping peak linear memory at `86.90 MB` (`< 96 MB` cap).
  - All RMSNorms, QK-RMSNorms, `SeriesPhase` projectors (`phase_k`, `phase_q`), and `logn` scalars stay in **FP32**.
- **Native `AggregationHead` (`sum`/`max`/`min` over all 103 quantiles):**
  - Split-plane **`Q6_G64`** (`low4 + high2`, 3-iter alternating LS, `50 B/group`) in both `mini` (`50.24 MB` total) and `small-back` (`84.39 MB` total), keeping `output_block` final projections in **FP16** and queries/norms/biases in **FP32**.

---

## `C3SHARD1` Binary Service Binding Handoff Format

In Architecture 2 (`chronos-3-small`), `c3-small-front` runs input/text embedding + encoder layers `0..6`, serializes the hidden state and run metadata into a compact binary `C3SHARD1` packet, and sends it via private Cloudflare Service Binding (`POST http://back/shard`) to `c3-small-back`:

1. `8 B` magic (`b"C3SHARD1"`) + `32 B` dimensions (`n_rows`, `n_targets`, `total_tokens`, `num_ctx_patches`, `num_out_patches`, `num_text_tokens`, `horizon`, `has_agg`).
2. Per-row normalization stats (`loc: f32`, `scale: f32`, `skip: u8`), compact byte masks (`attn_mask`, `ctx_mask`, `fut_cov_mask`, optional `agg_mask`), and signed `pos_ids: i32`.
3. Hidden states quantized to **IEEE FP16** (`n_rows × total_tokens × 768 × 2` bytes):
   - `168 / 64`: **`28.7 KB`**
   - `512 / 64`: **`60.3 KB`**
   - `512 / 1,024`: **`151.6 KB`**
   - `8,192 / 1,024`: **`874.4 KB`**

`c3-small-back` executes layers `7..11`, the 103-quantile monotone `softplus` head, and optional `AggregationHead`, returning raw `Float32Array` bytes (`26 KB` at `horizon=64`, `423 KB` at `horizon=1024 + agg`) so `c3-small-front` handles TTA (`mode: "accurate"`), floor/ceiling bounds, quantile selection, and JSON response formatting identically to `c3-mini`.

---

## Chronos-2 Legacy Artifact (`C2EDGE30`)

The Chronos-2 (`amazon/chronos-2`, revision `29ec3766d36d6f73f0696f85560a422f50e8498c`) static artifact (`88,732,816` bytes, SHA-256 `815ae63a963562e877a8a8b991e957310695f00a4b59dae698b429c70fc5cf9d`) remains supported via `npm run pack:c2`, [`engine/src/c2edge30.rs`](../engine/src/c2edge30.rs), and `workerd-c2.capnp`.
