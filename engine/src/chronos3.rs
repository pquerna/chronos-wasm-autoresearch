//! C3EDGE01: Specialized WebAssembly SIMD128 inference engine for Amazon Chronos-3.
//!
//! Compiles into three zero-generality targets via Cargo features:
//!   - `c3-mini`        (variant 1): Full 46M all-in-one Worker (50.24 MB weights, 79.36 MB peak WASM linear RAM, ~138 KB .wasm)
//!   - `c3-small-front` (variant 2): 2-Worker 156M shard A — front/text + L0..6 (84.94 MB weights)
//!   - `c3-small-back`  (variant 3): 2-Worker 156M shard B — L7..11 + output + agg (84.39 MB weights)
//!
//! Capabilities:
//!   - Univariate & multivariate / covariates (full GroupSelfAttention + SeriesPhase)
//!   - Natural-language text steering (TextPrefix.projector + FrameToken + ScaleHints + 11 tags)
//!   - Native sum / max / min AggregationHead
//!   - All 103 guaranteed non-crossing quantiles (0.001..0.999)

#![allow(dead_code, clippy::too_many_arguments, clippy::needless_range_loop, clippy::manual_is_multiple_of)]

use std::{arch::wasm32::*, cell::RefCell};

#[cfg(feature = "c3-mini")]
mod cfg {
    pub const VARIANT_ID: u32 = 1;
    pub const D: usize = 512;
    pub const FF: usize = 2048;
    pub const HEADS: usize = 8;
    pub const NUM_LAYERS: usize = 6;
    pub const HAS_FRONT: bool = true;
    pub const HAS_BACK: bool = true;
    pub const IS_LAST_SHARD: bool = true;
    pub const AGG_Q6: bool = true;
    pub const IO_INNER_Q8: bool = true;
    pub const EXPECTED_BYTES: usize = 50_243_656;
}

#[cfg(all(feature = "c3-small-front", not(feature = "c3-mini")))]
mod cfg {
    pub const VARIANT_ID: u32 = 2;
    pub const D: usize = 768;
    pub const FF: usize = 3072;
    pub const HEADS: usize = 12;
    pub const NUM_LAYERS: usize = 7;
    pub const HAS_FRONT: bool = true;
    pub const HAS_BACK: bool = false;
    pub const IS_LAST_SHARD: bool = false;
    pub const AGG_Q6: bool = false;
    pub const IO_INNER_Q8: bool = false;
    pub const EXPECTED_BYTES: usize = 84_939_952;
}

#[cfg(all(feature = "c3-small-back", not(feature = "c3-mini"), not(feature = "c3-small-front")))]
mod cfg {
    pub const VARIANT_ID: u32 = 3;
    pub const D: usize = 768;
    pub const FF: usize = 3072;
    pub const HEADS: usize = 12;
    pub const NUM_LAYERS: usize = 5;
    pub const HAS_FRONT: bool = false;
    pub const HAS_BACK: bool = true;
    pub const IS_LAST_SHARD: bool = true;
    pub const AGG_Q6: bool = true;
    pub const IO_INNER_Q8: bool = false;
    pub const EXPECTED_BYTES: usize = 84_390_056;
}

#[cfg(all(
    feature = "c3-small-1w",
    not(feature = "c3-mini"),
    not(feature = "c3-small-front"),
    not(feature = "c3-small-back"),
    not(feature = "c3-small-agg")
))]
mod cfg {
    pub const VARIANT_ID: u32 = 4;
    pub const D: usize = 768;
    pub const FF: usize = 3072;
    pub const HEADS: usize = 12;
    pub const NUM_LAYERS: usize = 12;
    pub const HAS_FRONT: bool = true;
    pub const HAS_BACK: bool = true;
    pub const IS_LAST_SHARD: bool = true;
    pub const AGG_Q6: bool = false;
    pub const IO_INNER_Q8: bool = true;
    pub const EXPECTED_BYTES: usize = 0;
}

#[cfg(all(
    feature = "c3-small-agg",
    not(feature = "c3-mini"),
    not(feature = "c3-small-front"),
    not(feature = "c3-small-back"),
    not(feature = "c3-small-1w")
))]
mod cfg {
    pub const VARIANT_ID: u32 = 5;
    pub const D: usize = 768;
    pub const FF: usize = 3072;
    pub const HEADS: usize = 12;
    pub const NUM_LAYERS: usize = 0;
    pub const HAS_FRONT: bool = false;
    pub const HAS_BACK: bool = false;
    pub const IS_LAST_SHARD: bool = true;
    pub const AGG_Q6: bool = false;
    pub const IO_INNER_Q8: bool = false;
    pub const EXPECTED_BYTES: usize = 23_607_112;
}

use cfg::*;

const HEAD_DIM: usize = 64;
const PATCH: usize = 16;
const IN_WIDTH: usize = PATCH * 3; // 48
const FRAME_IN: usize = 11;
const TEXT_EMBED_DIM: usize = 1024;
const NUM_ROW_TAGS: usize = 11;
const Q: usize = 103;
const MEDIAN_IDX: usize = 51;
const OUT_WIDTH: usize = Q * PATCH; // 1648
const AGG_TOK_IN: usize = D + PATCH + 1;
const AGG_TOK_PAD: usize = D + 64;

const MAX_CONTEXT: usize = 8192;
const MAX_HORIZON: usize = 1024;
const MAX_OUT_PATCHES: usize = MAX_HORIZON / PATCH; // 64
const MAX_TEXT_SLOTS: usize = 42; // up to 41 text slots + 1 tag
const MAX_TOKENS: usize = MAX_CONTEXT / PATCH + 1 + MAX_OUT_PATCHES + MAX_TEXT_SLOTS + 2; // 621
const MAX_ROWS: usize = 8;
const MAX_TARGETS: usize = 4;
const MAX_TARGET_HORIZON: usize = 1024; // n_targets * horizon <= 1024 (e.g. 1x1024, 2x512, 4x256)
const MAX_ROW_TOKENS: usize = 768;
const MAX_TOTAL_TEXT_VECS: usize = 96;
#[cfg(feature = "c3-mini")]
const TILE: usize = 64;
#[cfg(not(feature = "c3-mini"))]
const TILE: usize = 32;
const SINGLE_PASS_QKV: bool = VARIANT_ID == 1;
const BATCH_MULT: usize = if VARIANT_ID == 1 { 2 } else { 1 };

const LOGN_REF_TIME: f32 = 129.0;
const LOGN_REF_GROUP: f32 = 16.0;
const TIME_ENC_SCALE: f32 = 8192.0;
const EPS: f32 = 1e-6;
const SCALE_HINT_DISTANCE: f32 = 10.0;
const SCALE_HINT_TARGET_DISTANCE: f32 = 3.0;

#[allow(clippy::excessive_precision)]
const QUANTILE_INC_SCALE: [f32; Q] = [
    7.42126644e-01, 3.59925628e-01, 3.93277168e-01, 2.49521762e-01, 1.87705502e-01,
    1.52683944e-01, 1.29958019e-01, 1.13947757e-01, 1.02026626e-01, 9.27891359e-02,
    8.54125470e-02, 7.93820545e-02, 7.43584186e-02, 7.01087192e-02, 6.64675385e-02,
    6.33140430e-02, 6.05578534e-02, 5.81299774e-02, 5.59768043e-02, 5.40560409e-02,
    5.23338504e-02, 5.07828444e-02, 4.93806116e-02, 4.81086336e-02, 4.69514802e-02,
    4.58961874e-02, 4.49317917e-02, 4.40489613e-02, 4.32397127e-02, 4.24971618e-02,
    4.18153703e-02, 4.11891825e-02, 4.06140983e-02, 4.00861949e-02, 3.96020301e-02,
    3.91585864e-02, 3.87532040e-02, 3.83835472e-02, 3.80475596e-02, 3.77434306e-02,
    3.74695770e-02, 3.72245982e-02, 3.70072871e-02, 3.68165895e-02, 3.66515927e-02,
    3.65115367e-02, 3.63957696e-02, 3.63037735e-02, 3.62351313e-02, 3.61895375e-02,
    3.61667909e-02, 0.00000000e+00, 3.61667909e-02, 3.61895375e-02, 3.62351313e-02,
    3.63037735e-02, 3.63957696e-02, 3.65115367e-02, 3.66515927e-02, 3.68165895e-02,
    3.70072871e-02, 3.72245982e-02, 3.74695770e-02, 3.77434306e-02, 3.80475596e-02,
    3.83835472e-02, 3.87532040e-02, 3.91585864e-02, 3.96020301e-02, 4.00861949e-02,
    4.06140983e-02, 4.11891825e-02, 4.18153703e-02, 4.24971618e-02, 4.32397127e-02,
    4.40489613e-02, 4.49317917e-02, 4.58961874e-02, 4.69514802e-02, 4.81086336e-02,
    4.93806116e-02, 5.07828444e-02, 5.23338504e-02, 5.40560409e-02, 5.59768043e-02,
    5.81299774e-02, 6.05578534e-02, 6.33140430e-02, 6.64675385e-02, 7.01087192e-02,
    7.43584186e-02, 7.93820545e-02, 8.54125470e-02, 9.27891359e-02, 1.02026626e-01,
    1.13947757e-01, 1.29958019e-01, 1.52683944e-01, 1.87705502e-01, 2.49521762e-01,
    3.93277168e-01, 3.59925628e-01, 7.42126644e-01,
];

// --- Compile-time static byte offsets matching model/pack_chronos3.py ---
const fn fp16_bytes(rows: usize, cols: usize) -> usize {
    rows * cols * 2
}
const fn vec_bytes(len: usize) -> usize {
    len * 4
}
const fn q8_bytes(rows: usize, cols: usize) -> usize {
    assert!(cols % 64 == 0);
    rows * (cols / 64) * 66
}
const fn q6_bytes(rows: usize, cols: usize) -> usize {
    assert!(cols % 64 == 0);
    rows * (cols / 64) * 50
}
const fn agg_q_bytes(rows: usize, cols: usize) -> usize {
    if AGG_Q6 { q6_bytes(rows, cols) } else { q8_bytes(rows, cols) }
}
const fn io_inner_bytes(rows: usize, cols: usize) -> usize {
    if IO_INNER_Q8 { q8_bytes(rows, cols) } else { fp16_bytes(rows, cols) }
}

const OFF_HEADER: usize = 0;

// Front section offsets (valid when HAS_FRONT)
const OFF_IN_HID_W: usize = OFF_HEADER + 16;
const OFF_IN_HID_B: usize = OFF_IN_HID_W + fp16_bytes(FF, IN_WIDTH);
const OFF_IN_OUT_W: usize = OFF_IN_HID_B + vec_bytes(FF);
const OFF_IN_OUT_B: usize = OFF_IN_OUT_W + io_inner_bytes(D, FF);
const OFF_IN_RES_W: usize = OFF_IN_OUT_B + vec_bytes(D);
const OFF_IN_RES_B: usize = OFF_IN_RES_W + fp16_bytes(D, IN_WIDTH);
const OFF_FRAME_HID_W: usize = OFF_IN_RES_B + vec_bytes(D);
const OFF_FRAME_HID_B: usize = OFF_FRAME_HID_W + fp16_bytes(FF, FRAME_IN);
const OFF_FRAME_OUT_W: usize = OFF_FRAME_HID_B + vec_bytes(FF);
const OFF_FRAME_OUT_B: usize = OFF_FRAME_OUT_W + io_inner_bytes(D, FF);
const OFF_FRAME_RES_W: usize = OFF_FRAME_OUT_B + vec_bytes(D);
const OFF_FRAME_RES_B: usize = OFF_FRAME_RES_W + fp16_bytes(D, FRAME_IN);
const OFF_TEXT_SENTINEL: usize = OFF_FRAME_RES_B + vec_bytes(D);
const OFF_TEXT_TAGS: usize = OFF_TEXT_SENTINEL + vec_bytes(D);
const OFF_TEXT_PROJ_HID_W: usize = OFF_TEXT_TAGS + vec_bytes(NUM_ROW_TAGS * TEXT_EMBED_DIM);
const OFF_TEXT_PROJ_HID_B: usize = OFF_TEXT_PROJ_HID_W + q8_bytes(FF, TEXT_EMBED_DIM);
const OFF_TEXT_PROJ_OUT_W: usize = OFF_TEXT_PROJ_HID_B + vec_bytes(FF);
const OFF_TEXT_PROJ_OUT_B: usize = OFF_TEXT_PROJ_OUT_W + q8_bytes(D, FF);
const OFF_TEXT_PROJ_RES_W: usize = OFF_TEXT_PROJ_OUT_B + vec_bytes(D);
const OFF_TEXT_PROJ_RES_B: usize = OFF_TEXT_PROJ_RES_W + q8_bytes(D, TEXT_EMBED_DIM);
const OFF_REG: usize = OFF_TEXT_PROJ_RES_B + vec_bytes(D);
const FRONT_END: usize = OFF_REG + vec_bytes(D);

const OFF_LAYERS: usize = if HAS_FRONT { FRONT_END } else { OFF_HEADER + 16 };

// Per-encoder-layer fixed relative offsets
const L_TIME_NORM: usize = 0;
const L_TIME_Q: usize = L_TIME_NORM + vec_bytes(D);
const L_TIME_K: usize = L_TIME_Q + q8_bytes(D, D);
const L_TIME_V: usize = L_TIME_K + q8_bytes(D, D);
const L_TIME_O: usize = L_TIME_V + q8_bytes(D, D);
const L_TIME_QNORM: usize = L_TIME_O + q8_bytes(D, D);
const L_TIME_KNORM: usize = L_TIME_QNORM + vec_bytes(HEAD_DIM);
const L_TIME_LOGN: usize = L_TIME_KNORM + vec_bytes(HEAD_DIM);
const L_GRP_NORM: usize = L_TIME_LOGN + vec_bytes(HEADS);
const L_GRP_Q: usize = L_GRP_NORM + vec_bytes(D);
const L_GRP_K: usize = L_GRP_Q + q8_bytes(D, D);
const L_GRP_V: usize = L_GRP_K + q8_bytes(D, D);
const L_GRP_O: usize = L_GRP_V + q8_bytes(D, D);
const L_GRP_QNORM: usize = L_GRP_O + q8_bytes(D, D);
const L_GRP_KNORM: usize = L_GRP_QNORM + vec_bytes(HEAD_DIM);
const L_GRP_LOGN: usize = L_GRP_KNORM + vec_bytes(HEAD_DIM);
const L_GRP_PHASE: usize = L_GRP_LOGN + vec_bytes(HEADS);
const L_FF_NORM: usize = L_GRP_PHASE + vec_bytes(HEADS * D);
const L_FF_WI: usize = L_FF_NORM + vec_bytes(D);
const L_FF_WO: usize = L_FF_WI + q8_bytes(FF, D);
const LAYER_STRIDE: usize = L_FF_WO + q8_bytes(D, FF);

const OFF_BACK: usize = OFF_LAYERS + NUM_LAYERS * LAYER_STRIDE;

// Back section offsets (valid when HAS_BACK)
const OFF_FINAL_NORM: usize = OFF_BACK;
const OFF_OUT_HID_W: usize = OFF_FINAL_NORM + vec_bytes(D);
const OFF_OUT_HID_B: usize = OFF_OUT_HID_W + io_inner_bytes(FF, D);
const OFF_OUT_OUT_W: usize = OFF_OUT_HID_B + vec_bytes(FF);
const OFF_OUT_OUT_B: usize = OFF_OUT_OUT_W + fp16_bytes(OUT_WIDTH, FF);
const OFF_OUT_RES_W: usize = OFF_OUT_OUT_B + vec_bytes(OUT_WIDTH);
const OFF_OUT_RES_B: usize = OFF_OUT_RES_W + fp16_bytes(OUT_WIDTH, D);

// Aggregation head offsets
const OFF_AGG_TOK_HID_W: usize = OFF_OUT_RES_B + vec_bytes(OUT_WIDTH);
const OFF_AGG_TOK_HID_B: usize = OFF_AGG_TOK_HID_W + agg_q_bytes(FF, AGG_TOK_PAD);
const OFF_AGG_TOK_OUT_W: usize = OFF_AGG_TOK_HID_B + vec_bytes(FF);
const OFF_AGG_TOK_OUT_B: usize = OFF_AGG_TOK_OUT_W + agg_q_bytes(D, FF);
const OFF_AGG_TOK_RES_W: usize = OFF_AGG_TOK_OUT_B + vec_bytes(D);
const OFF_AGG_TOK_RES_B: usize = OFF_AGG_TOK_RES_W + agg_q_bytes(D, AGG_TOK_PAD);
const OFF_AGG_QUERIES: usize = OFF_AGG_TOK_RES_B + vec_bytes(D);
const OFF_AGG_LAYERS: usize = OFF_AGG_QUERIES + vec_bytes(3 * D);

const A_ATTN_NORM: usize = 0;
const A_ATTN_Q: usize = A_ATTN_NORM + vec_bytes(D);
const A_ATTN_K: usize = A_ATTN_Q + agg_q_bytes(D, D);
const A_ATTN_V: usize = A_ATTN_K + agg_q_bytes(D, D);
const A_ATTN_O: usize = A_ATTN_V + agg_q_bytes(D, D);
const A_ATTN_QNORM: usize = A_ATTN_O + agg_q_bytes(D, D);
const A_ATTN_KNORM: usize = A_ATTN_QNORM + vec_bytes(HEAD_DIM);
const A_FF_NORM: usize = A_ATTN_KNORM + vec_bytes(HEAD_DIM);
const A_FF_WI: usize = A_FF_NORM + vec_bytes(D);
const A_FF_WO: usize = A_FF_WI + agg_q_bytes(FF, D);
const AGG_LAYER_STRIDE: usize = A_FF_WO + agg_q_bytes(D, FF);

const OFF_AGG_FINAL_NORM: usize = OFF_AGG_LAYERS + 2 * AGG_LAYER_STRIDE;
const OFF_AGG_OUT_HID_W: usize = OFF_AGG_FINAL_NORM + vec_bytes(D);
const OFF_AGG_OUT_HID_B: usize = OFF_AGG_OUT_HID_W + agg_q_bytes(FF, D);
const OFF_AGG_OUT_OUT_W: usize = OFF_AGG_OUT_HID_B + vec_bytes(FF);
const OFF_AGG_OUT_OUT_B: usize = OFF_AGG_OUT_OUT_W + fp16_bytes(Q, FF);
const OFF_AGG_OUT_RES_W: usize = OFF_AGG_OUT_OUT_B + vec_bytes(Q);
const OFF_AGG_OUT_RES_B: usize = OFF_AGG_OUT_RES_W + fp16_bytes(Q, D);
const BACK_END: usize = OFF_AGG_OUT_RES_B + vec_bytes(Q);

const TOTAL_BYTES: usize = if HAS_BACK { BACK_END } else { OFF_BACK };
#[cfg(not(any(feature = "c3-small-1w", feature = "c3-small-agg")))]
const _: () = assert!(TOTAL_BYTES == EXPECTED_BYTES);

#[cfg(feature = "c3-mini")]
const fn sw_len(rows: usize, cols: usize) -> usize {
    rows * (cols / 64)
}
#[cfg(feature = "c3-mini")]
const SW_IN_OUT: usize = 0;
#[cfg(feature = "c3-mini")]
const SW_FRAME_OUT: usize = SW_IN_OUT + sw_len(D, FF);
#[cfg(feature = "c3-mini")]
const SW_TEXT_PROJ_HID: usize = SW_FRAME_OUT + sw_len(D, FF);
#[cfg(feature = "c3-mini")]
const SW_TEXT_PROJ_OUT: usize = SW_TEXT_PROJ_HID + sw_len(FF, TEXT_EMBED_DIM);
#[cfg(feature = "c3-mini")]
const SW_TEXT_PROJ_RES: usize = SW_TEXT_PROJ_OUT + sw_len(D, FF);
#[cfg(feature = "c3-mini")]
const SW_LAYERS: usize = SW_TEXT_PROJ_RES + sw_len(D, TEXT_EMBED_DIM);
#[cfg(feature = "c3-mini")]
const SW_L_TIME_KVQ: usize = 0;
#[cfg(feature = "c3-mini")]
const SW_L_TIME_O: usize = SW_L_TIME_KVQ + 3 * sw_len(D, D);
#[cfg(feature = "c3-mini")]
const SW_L_GRP_KVQ: usize = SW_L_TIME_O + sw_len(D, D);
#[cfg(feature = "c3-mini")]
const SW_L_GRP_O: usize = SW_L_GRP_KVQ + 3 * sw_len(D, D);
#[cfg(feature = "c3-mini")]
const SW_L_FF_WI: usize = SW_L_GRP_O + sw_len(D, D);
#[cfg(feature = "c3-mini")]
const SW_L_FF_WO: usize = SW_L_FF_WI + sw_len(FF, D);
#[cfg(feature = "c3-mini")]
const SW_LAYER_STRIDE: usize = SW_L_FF_WO + sw_len(D, FF);
#[cfg(feature = "c3-mini")]
const SW_OUT_HID: usize = SW_LAYERS + NUM_LAYERS * SW_LAYER_STRIDE;
#[cfg(feature = "c3-mini")]
const SW_TOTAL: usize = SW_OUT_HID + sw_len(FF, D);

// --- Low-level IEEE-754 FP16 & SIMD helpers ---

/// Fast predictable FP16 -> FP32 for finite non-NaN quantization group scales (inline, zero branches).
#[inline(always)]
fn f16_scale_to_f32(bits: u16) -> f32 {
    let b = u32::from(bits);
    let sign = (b & 0x8000) << 16;
    let abs_h = b & 0x7fff;
    let norm = f32::from_bits(sign | ((abs_h << 13) + 0x3800_0000));
    let sub_mag = ((b & 0x03ff) as f32) * (1.0 / 16_777_216.0);
    let sub = f32::from_bits(sign | sub_mag.to_bits());
    if abs_h >= 0x0400 { norm } else { sub }
}

#[inline(always)]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let val = (frac as f32) * (1.0 / 16_777_216.0);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

#[inline(always)]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    if exp > 15 {
        return sign | 0x7bff; // clamp finite to max FP16 (65504.0)
    }
    if exp >= -14 {
        let e = ((exp + 15) as u16) << 10;
        let round = frac + 0x1000;
        let f = (round >> 13) as u16;
        return sign | e.wrapping_add(f);
    }
    if exp < -24 {
        return sign;
    }
    let m = (frac | 0x0080_0000) >> (-14 - exp + 13);
    sign | (m as u16)
}

#[inline(always)]
fn f16x4_vec_to_f32x4(h_u16: v128) -> v128 {
    let h = u32x4_extend_low_u16x8(h_u16);
    let sign = i32x4_shl(v128_and(h, i32x4_splat(0x8000)), 16);
    let abs_h = v128_and(h, i32x4_splat(0x7fff));
    let norm = i32x4_add(i32x4_shl(abs_h, 13), i32x4_splat(0x3800_0000));
    let sub = f32x4_mul(
        f32x4_convert_i32x4(abs_h),
        f32x4_splat(1.0 / 16_777_216.0),
    );
    v128_or(sign, v128_bitselect(sub, norm, i32x4_lt(abs_h, i32x4_splat(0x0400))))
}

/// # Safety
/// `p` must be valid for reading 8 contiguous bytes.
#[inline(always)]
unsafe fn f16x4_load_to_f32x4(p: *const u8) -> v128 {
    // SAFETY: Caller guarantees `p` is readable for 8 bytes.
    f16x4_vec_to_f32x4(unsafe { v128_load64_zero(p.cast()) })
}

/// # Safety
/// `p` must be valid for reading 2 contiguous bytes.
#[inline(always)]
unsafe fn f16_load1_splat_to_f32x4(p: *const u8) -> v128 {
    // SAFETY: Caller guarantees `p` is readable for 2 bytes.
    f16x4_vec_to_f32x4(unsafe { v128_load16_splat(p.cast()) })
}

#[inline(always)]
fn hsum2_f32x4(s0: v128, s1: v128) -> v128 {
    let a01 = f32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(s0, s1),
        i32x4_shuffle::<1, 3, 5, 7>(s0, s1),
    );
    f32x4_add(
        i32x4_shuffle::<0, 2, 0, 2>(a01, a01),
        i32x4_shuffle::<1, 3, 1, 3>(a01, a01),
    )
}

#[inline(always)]
fn hsum4_f32x4(s0: v128, s1: v128, s2: v128, s3: v128) -> v128 {
    let a01 = f32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(s0, s1),
        i32x4_shuffle::<1, 3, 5, 7>(s0, s1),
    );
    let a23 = f32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(s2, s3),
        i32x4_shuffle::<1, 3, 5, 7>(s2, s3),
    );
    f32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(a01, a23),
        i32x4_shuffle::<1, 3, 5, 7>(a01, a23),
    )
}

#[inline(always)]
fn hsum4_i32x4(s0: v128, s1: v128, s2: v128, s3: v128) -> v128 {
    let a01 = i32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(s0, s1),
        i32x4_shuffle::<1, 3, 5, 7>(s0, s1),
    );
    let a23 = i32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(s2, s3),
        i32x4_shuffle::<1, 3, 5, 7>(s2, s3),
    );
    i32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(a01, a23),
        i32x4_shuffle::<1, 3, 5, 7>(a01, a23),
    )
}

#[inline(always)]
unsafe fn dot32_i16x8(w0: v128, w1: v128, w2: v128, w3: v128, p: *const i16) -> v128 {
    // SAFETY: Caller guarantees `p` is readable for 32 contiguous `i16` elements.
    unsafe {
        let mut d = i32x4_dot_i16x8(w0, v128_load(p.cast()));
        d = i32x4_add(d, i32x4_dot_i16x8(w1, v128_load(p.add(8).cast())));
        d = i32x4_add(d, i32x4_dot_i16x8(w2, v128_load(p.add(16).cast())));
        i32x4_add(d, i32x4_dot_i16x8(w3, v128_load(p.add(24).cast())))
    }
}

#[inline(always)]
unsafe fn dot32_q8_row(x0: v128, x1: v128, x2: v128, x3: v128, qp: *const u8) -> v128 {
    // SAFETY: Caller guarantees `qp` is readable for 32 contiguous `u8` bytes.
    unsafe {
        let q0 = v128_load(qp.cast());
        let d0 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(q0), x0);
        let d1 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(q0), x1);
        let q1 = v128_load(qp.add(16).cast());
        let d2 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(q1), x2);
        let d3 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(q1), x3);
        i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3))
    }
}

#[inline(always)]
unsafe fn q8_quad_half(
    w0: v128,
    w1: v128,
    w2: v128,
    w3: v128,
    w_scale_v: v128,
    xp0: *const i16,
    acc: v128,
) -> v128 {
    // SAFETY: Caller guarantees `xp0` is readable for 32 `i16` elements per token across all 4 tokens (`QT_GRP_STRIDE`-strided).
    unsafe {
        let s0 = dot32_i16x8(w0, w1, w2, w3, xp0);
        let s1 = dot32_i16x8(w0, w1, w2, w3, xp0.add(64));
        let s2 = dot32_i16x8(w0, w1, w2, w3, xp0.add(128));
        let s3 = dot32_i16x8(w0, w1, w2, w3, xp0.add(192));
        let dots = hsum4_i32x4(s0, s1, s2, s3);
        f32x4_relaxed_madd(f32x4_convert_i32x4(dots), w_scale_v, acc)
    }
}

#[cfg(feature = "c3-mini")]
#[inline(always)]
unsafe fn q12_quad_half(
    w0: v128,
    w1: v128,
    w2: v128,
    w3: v128,
    w_scale_v: v128,
    xp0: *const i16,
    acc: v128,
) -> v128 {
    // SAFETY: Caller guarantees `xp0` is readable for 32 `i16` elements per token across all 4 tokens (`QT_GRP_STRIDE`-strided).
    unsafe {
        let s0 = f32x4_convert_i32x4(dot32_i16x8(w0, w1, w2, w3, xp0));
        let s1 = f32x4_convert_i32x4(dot32_i16x8(w0, w1, w2, w3, xp0.add(64)));
        let s2 = f32x4_convert_i32x4(dot32_i16x8(w0, w1, w2, w3, xp0.add(128)));
        let s3 = f32x4_convert_i32x4(dot32_i16x8(w0, w1, w2, w3, xp0.add(192)));
        let dots = hsum4_f32x4(s0, s1, s2, s3);
        f32x4_add(acc, f32x4_mul(dots, w_scale_v))
    }
}

#[inline(always)]
fn read_f32_le(w: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(w[off..off + 4].try_into().unwrap())
}

/// Fast SIMD exp(x) for x <= 0: max rel error < 3e-7 on [-88, 0].
#[inline(always)]
fn fast_exp_neg_x4(x: v128) -> v128 {
    let min_v = f32x4_splat(-87.33654);
    let clamped = f32x4_pmax(min_v, x);
    let log2e = f32x4_splat(core::f32::consts::LOG2_E);
    let n_f = f32x4_nearest(f32x4_mul(clamped, log2e));
    let r = f32x4_relaxed_madd(
        n_f,
        f32x4_splat(2.121_944_4e-4),
        f32x4_relaxed_madd(n_f, f32x4_splat(-710.0 / 1024.0), clamped),
    );
    let mut p = f32x4_splat(1.388_888_9e-3);
    p = f32x4_relaxed_madd(p, r, f32x4_splat(8.333_334e-3));
    p = f32x4_relaxed_madd(p, r, f32x4_splat(4.166_666_8e-2));
    p = f32x4_relaxed_madd(p, r, f32x4_splat(1.666_666_7e-1));
    p = f32x4_relaxed_madd(p, r, f32x4_splat(5.0e-1));
    p = f32x4_relaxed_madd(p, r, f32x4_splat(1.0));
    p = f32x4_relaxed_madd(p, r, f32x4_splat(1.0));
    let pow2 = i32x4_shl(f32x4_add(n_f, f32x4_splat(12583039.0)), 23);
    let res = f32x4_mul(p, pow2);
    v128_and(res, f32x4_gt(x, min_v))
}

#[inline(always)]
fn softplus_x4(x: v128) -> v128 {
    let zero = f32x4_splat(0.0);
    let abs_x = f32x4_abs(x);
    let u = fast_exp_neg_x4(f32x4_neg(abs_x));
    let z = f32x4_div(u, f32x4_add(f32x4_splat(2.0), u));
    let z2 = f32x4_mul(z, z);
    let mut p = f32x4_splat(1.0 / 11.0);
    p = f32x4_relaxed_madd(p, z2, f32x4_splat(1.0 / 9.0));
    p = f32x4_relaxed_madd(p, z2, f32x4_splat(1.0 / 7.0));
    p = f32x4_relaxed_madd(p, z2, f32x4_splat(1.0 / 5.0));
    p = f32x4_relaxed_madd(p, z2, f32x4_splat(1.0 / 3.0));
    p = f32x4_relaxed_madd(p, z2, f32x4_splat(1.0));
    let ln1p_u = f32x4_mul(f32x4_mul(f32x4_splat(2.0), z), p);
    f32x4_add(f32x4_pmax(x, zero), ln1p_u)
}

#[inline(never)]
fn add_bias_silu_inplace(x: &mut [f32], n_tokens: usize, out_dim: usize, w: &[u8], b_off: usize) {
    assert!(out_dim % 8 == 0 && x.len() >= n_tokens * out_dim);
    let bp = w[b_off..b_off + out_dim * 4].as_ptr();
    let zero = f32x4_splat(0.0);
    let one = f32x4_splat(1.0);
    for t in 0..n_tokens {
        // SAFETY: Release `assert!` verified `out_dim % 8 == 0`, `x.len() >= n_tokens * out_dim`, and `w[b_off..b_off + out_dim * 4]` is in bounds.
        unsafe {
            let xp = x.as_mut_ptr().add(t * out_dim);
            let mut i = 0;
            while i + 8 <= out_dim {
                let v0 = f32x4_add(v128_load(xp.add(i).cast()), v128_load(bp.add(i * 4).cast()));
                let v1 = f32x4_add(v128_load(xp.add(i + 4).cast()), v128_load(bp.add((i + 4) * 4).cast()));
                let e0 = fast_exp_neg_x4(f32x4_neg(f32x4_abs(v0)));
                let e1 = fast_exp_neg_x4(f32x4_neg(f32x4_abs(v1)));
                let num0 = v128_bitselect(f32x4_mul(v0, e0), v0, f32x4_lt(v0, zero));
                let num1 = v128_bitselect(f32x4_mul(v1, e1), v1, f32x4_lt(v1, zero));
                v128_store(xp.add(i).cast(), f32x4_div(num0, f32x4_add(one, e0)));
                v128_store(xp.add(i + 4).cast(), f32x4_div(num1, f32x4_add(one, e1)));
                i += 8;
            }
        }
    }
}

#[inline(never)]
fn silu_inplace(x: &mut [f32]) {
    let n = x.len();
    let mut i = 0;
    // SAFETY: Loop bounds `i + 4 <= n` and `i < n` keep all SIMD/scalar loads and stores within `x[..n]`.
    unsafe {
        let xp = x.as_mut_ptr();
        let zero = f32x4_splat(0.0);
        let one = f32x4_splat(1.0);
        while i + 8 <= n {
            let v0 = v128_load(xp.add(i).cast());
            let v1 = v128_load(xp.add(i + 4).cast());
            let e0 = fast_exp_neg_x4(f32x4_neg(f32x4_abs(v0)));
            let e1 = fast_exp_neg_x4(f32x4_neg(f32x4_abs(v1)));
            let num0 = v128_bitselect(f32x4_mul(v0, e0), v0, f32x4_lt(v0, zero));
            let num1 = v128_bitselect(f32x4_mul(v1, e1), v1, f32x4_lt(v1, zero));
            v128_store(xp.add(i).cast(), f32x4_div(num0, f32x4_add(one, e0)));
            v128_store(xp.add(i + 4).cast(), f32x4_div(num1, f32x4_add(one, e1)));
            i += 8;
        }
        while i + 4 <= n {
            let v = v128_load(xp.add(i).cast());
            let abs_v = f32x4_abs(v);
            let e = fast_exp_neg_x4(f32x4_neg(abs_v));
            let num = v128_bitselect(f32x4_mul(v, e), v, f32x4_lt(v, zero));
            let res = f32x4_div(num, f32x4_add(one, e));
            v128_store(xp.add(i).cast(), res);
            i += 4;
        }
    }
    while i < n {
        let a = x[i];
        x[i] = a / (1.0 + (-a).exp());
        i += 1;
    }
}

#[cfg(any(feature = "c3-mini", feature = "c3-small-agg"))]
#[inline(always)]
unsafe fn quant64_2u7(sp: *const f32, dp_hi: *mut u8, q_inv: v128) {
    // SAFETY: Caller guarantees `sp` is readable for 64 `f32` elements and `dp_hi` is writable for 128 `u8` bytes (64 hi + 64 lo).
    let dp_lo = unsafe { dp_hi.add(64) };
    let bias = i16x8_splat(8192);
    let m127 = i16x8_splat(127);
    macro_rules! q16 {
        ($c:expr) => {{
            let a0 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(sp.add($c).cast()), q_inv)));
            let b0 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(sp.add($c + 4).cast()), q_inv)));
            let u0 = i16x8_add(i16x8_narrow_i32x4(a0, b0), bias);
            let a1 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(sp.add($c + 8).cast()), q_inv)));
            let b1 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(sp.add($c + 12).cast()), q_inv)));
            let u1 = i16x8_add(i16x8_narrow_i32x4(a1, b1), bias);
            v128_store(dp_hi.add($c).cast(), u8x16_narrow_i16x8(u16x8_shr(u0, 7), u16x8_shr(u1, 7)));
            v128_store(dp_lo.add($c).cast(), u8x16_narrow_i16x8(v128_and(u0, m127), v128_and(u1, m127)));
        }};
    }
    // SAFETY: Caller guarantees `sp` is readable for 64 `f32` elements and `dp_hi` is writable for 128 `u8` bytes (64 hi + 64 lo).
    unsafe {
        q16!(0);
        q16!(16);
        q16!(32);
        q16!(48);
    }
}

#[cfg(feature = "c3-mini")]
#[inline(never)]
fn silu_prepare_qt<const N: usize>(x: &mut [f32], n: usize, qt: &mut QuantTile) {
    const { assert!(N % 64 == 0 && N <= FF) };
    assert!(n <= TILE && x.len() >= n * N);
    let ng = N >> 6;
    let zero = f32x4_splat(0.0);
    let one = f32x4_splat(1.0);
    for t in 0..n {
        let mut m0 = zero;
        let mut m1 = zero;
        let mut m2 = zero;
        let mut m3 = zero;
        // SAFETY: Compile-time and release `assert!` verified `N % 64 == 0`, `N <= FF`, `n <= TILE`, and `x.len() >= n * N`; `qt` holds `TILE` rows of `FF` elements.
        unsafe {
            let rp = x.as_mut_ptr().add(t * N);
            let mut j = 0;
            while j + 16 <= N {
                let v0 = v128_load(rp.add(j).cast());
                let v1 = v128_load(rp.add(j + 4).cast());
                let e0 = fast_exp_neg_x4(f32x4_neg(f32x4_abs(v0)));
                let e1 = fast_exp_neg_x4(f32x4_neg(f32x4_abs(v1)));
                let r0 = f32x4_div(v128_bitselect(f32x4_mul(v0, e0), v0, f32x4_lt(v0, zero)), f32x4_add(one, e0));
                let r1 = f32x4_div(v128_bitselect(f32x4_mul(v1, e1), v1, f32x4_lt(v1, zero)), f32x4_add(one, e1));
                v128_store(rp.add(j).cast(), r0);
                v128_store(rp.add(j + 4).cast(), r1);
                m0 = f32x4_pmax(m0, f32x4_abs(r0));
                m1 = f32x4_pmax(m1, f32x4_abs(r1));

                let v2 = v128_load(rp.add(j + 8).cast());
                let v3 = v128_load(rp.add(j + 12).cast());
                let e2 = fast_exp_neg_x4(f32x4_neg(f32x4_abs(v2)));
                let e3 = fast_exp_neg_x4(f32x4_neg(f32x4_abs(v3)));
                let r2 = f32x4_div(v128_bitselect(f32x4_mul(v2, e2), v2, f32x4_lt(v2, zero)), f32x4_add(one, e2));
                let r3 = f32x4_div(v128_bitselect(f32x4_mul(v3, e3), v3, f32x4_lt(v3, zero)), f32x4_add(one, e3));
                v128_store(rp.add(j + 8).cast(), r2);
                v128_store(rp.add(j + 12).cast(), r3);
                m2 = f32x4_pmax(m2, f32x4_abs(r2));
                m3 = f32x4_pmax(m3, f32x4_abs(r3));
                j += 16;
            }
            let mv = f32x4_pmax(f32x4_pmax(m0, m1), f32x4_pmax(m2, m3));
            let max_abs = f32x4_extract_lane::<0>(mv)
                .max(f32x4_extract_lane::<1>(mv))
                .max(f32x4_extract_lane::<2>(mv))
                .max(f32x4_extract_lane::<3>(mv));
            let (scale, inv_s) = if max_abs > 1e-30 { (max_abs / 8191.0, 8191.0 / max_abs) } else { (0.0, 0.0) };
            *qt.scales.as_mut_ptr().add(t) = scale;
            let inv = f32x4_splat(inv_s);
            let vp = (qt.vals.as_mut_ptr() as *mut u8).add(t * 128);
            for g in 0..ng {
                quant64_2u7(rp.add(g * 64), vp.add(g * (QT_GRP_STRIDE * 2)), inv);
            }
        }
    }
}

#[inline(always)]
fn sinh_x4(x: v128) -> v128 {
    let abs_x = f32x4_abs(x);
    let sign_x = v128_and(x, i32x4_splat(i32::MIN));
    let clamped = f32x4_pmin(abs_x, f32x4_splat(87.0));
    let e_neg = fast_exp_neg_x4(f32x4_neg(clamped));
    let exp_abs = f32x4_div(f32x4_splat(1.0), e_neg);
    let large = f32x4_mul(f32x4_splat(0.5), f32x4_sub(exp_abs, e_neg));
    let x2 = f32x4_mul(abs_x, abs_x);
    let mut p = f32x4_splat(1.0 / 362_880.0);
    p = f32x4_relaxed_madd(p, x2, f32x4_splat(1.0 / 5_040.0));
    p = f32x4_relaxed_madd(p, x2, f32x4_splat(1.0 / 120.0));
    p = f32x4_relaxed_madd(p, x2, f32x4_splat(1.0 / 6.0));
    let small = f32x4_relaxed_madd(f32x4_mul(abs_x, x2), p, abs_x);
    let mag = v128_bitselect(small, large, f32x4_lt(abs_x, f32x4_splat(0.5)));
    v128_or(v128_or(sign_x, mag), f32x4_ne(x, x))
}

#[inline(always)]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

#[cfg(feature = "c3-mini")]
#[inline(always)]
unsafe fn q12_blk4_half<const T: usize>(
    wp: *const i16,
    xp_h: *const i16,
    w_scale_v: v128,
    acc0: &mut v128,
    acc1: &mut v128,
    acc2: &mut v128,
    acc3: &mut v128,
) {
    // SAFETY: Caller guarantees `wp` holds 4x32 `i16` weights and `xp_h` holds `T` token rows of 32 `i16` elements.
    unsafe {
        let wp0 = wp;
        let wp1 = wp.add(64);
        let wp2 = wp.add(128);
        let wp3 = wp.add(192);
        macro_rules! tok {
            ($t:expr, $acc:ident) => {
                if T > $t {
                    let xp = xp_h.add($t * 64);
                    let x0 = v128_load(xp.cast());
                    let x1 = v128_load(xp.add(8).cast());
                    let x2 = v128_load(xp.add(16).cast());
                    let x3 = v128_load(xp.add(24).cast());
                    let d0 = f32x4_convert_i32x4(dot32_i16x8(x0, x1, x2, x3, wp0));
                    let d1 = f32x4_convert_i32x4(dot32_i16x8(x0, x1, x2, x3, wp1));
                    let d2 = f32x4_convert_i32x4(dot32_i16x8(x0, x1, x2, x3, wp2));
                    let d3 = f32x4_convert_i32x4(dot32_i16x8(x0, x1, x2, x3, wp3));
                    let dots = hsum4_f32x4(d0, d1, d2, d3);
                    *$acc = f32x4_relaxed_madd(dots, w_scale_v, *$acc);
                }
            };
        }
        tok!(0, acc0);
        tok!(1, acc1);
        tok!(2, acc2);
        tok!(3, acc3);
    }
}

#[cfg(feature = "c3-mini")]
#[inline(never)]
fn q12_blk4_tile_add<const IN: usize, const OUT: usize, const T: usize>(
    s_base: *const f32,
    q_base: *const i16,
    xp: *const i16,
    xsp: *const f32,
    yp: *mut f32,
) {
    const { assert!(IN % 64 == 0 && OUT % 4 == 0 && T >= 1 && T <= 4) };
    let ng = IN / 64;
    let nb = OUT / 4;
    // SAFETY: Caller guarantees `s_base`, `q_base`, `xp`, `xsp`, and `y_base` cover `IN`/`OUT`/`T` dimensions.
    unsafe {
        let xs0 = f32x4_splat(*xsp);
        let xs1 = if T > 1 { f32x4_splat(*xsp.add(1)) } else { xs0 };
        let xs2 = if T > 2 { f32x4_splat(*xsp.add(2)) } else { xs0 };
        let xs3 = if T > 3 { f32x4_splat(*xsp.add(3)) } else { xs0 };
        for rb in 0..nb {
            let r = rb * 4;
            let rs_ptr = s_base.add(rb * ng * 4);
            let rq_ptr = q_base.add(rb * ng * 256);
            let mut acc0 = f32x4_splat(0.0);
            let mut acc1 = f32x4_splat(0.0);
            let mut acc2 = f32x4_splat(0.0);
            let mut acc3 = f32x4_splat(0.0);
            for g in 0..ng {
                let w_scale_v = v128_load(rs_ptr.add(g * 4).cast());
                let wp_g = rq_ptr.add(g * 256);
                let xp_g = xp.add(g * QT_GRP_STRIDE);
                q12_blk4_half::<T>(wp_g, xp_g, w_scale_v, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
                q12_blk4_half::<T>(wp_g.add(32), xp_g.add(32), w_scale_v, &mut acc0, &mut acc1, &mut acc2, &mut acc3);
            }
            let d0 = yp.add(r);
            v128_store(d0.cast(), f32x4_relaxed_madd(acc0, xs0, v128_load(d0.cast())));
            if T > 1 {
                let d1 = yp.add(OUT + r);
                v128_store(d1.cast(), f32x4_relaxed_madd(acc1, xs1, v128_load(d1.cast())));
            }
            if T > 2 {
                let d2 = yp.add(2 * OUT + r);
                v128_store(d2.cast(), f32x4_relaxed_madd(acc2, xs2, v128_load(d2.cast())));
            }
            if T > 3 {
                let d3 = yp.add(3 * OUT + r);
                v128_store(d3.cast(), f32x4_relaxed_madd(acc3, xs3, v128_load(d3.cast())));
            }
        }
    }
}

#[cfg(feature = "c3-mini")]
#[inline(never)]
fn q12_blk4_mat_add_prepared<const IN: usize, const OUT: usize>(
    w_scales: &[f32],
    w_vals: &[i16],
    qt: &QuantTile,
    n: usize,
    y: &mut [f32],
) {
    let s_base = w_scales.as_ptr();
    let q_base = w_vals.as_ptr();
    let mut token = 0;
    while token < n {
        let rem = n - token;
        // SAFETY: Release `assert!` verified `n <= TILE`, `y.len() >= n * OUT`, and `w_scales`/`w_vals` cover `IN x OUT`.
        let xp = unsafe { qt.vals.as_ptr().add(token * 64) };
        // SAFETY: Release `assert!` verified `n <= TILE`, `y.len() >= n * OUT`, and `w_scales`/`w_vals` cover `IN x OUT`.
        let xsp = unsafe { qt.scales.as_ptr().add(token) };
        // SAFETY: Release `assert!` verified `n <= TILE`, `y.len() >= n * OUT`, and `w_scales`/`w_vals` cover `IN x OUT`.
        let yp = unsafe { y.as_mut_ptr().add(token * OUT) };
        if rem >= 4 {
            q12_blk4_tile_add::<IN, OUT, 4>(s_base, q_base, xp, xsp, yp);
            token += 4;
        } else {
            match rem {
                1 => q12_blk4_tile_add::<IN, OUT, 1>(s_base, q_base, xp, xsp, yp),
                2 => q12_blk4_tile_add::<IN, OUT, 2>(s_base, q_base, xp, xsp, yp),
                _ => q12_blk4_tile_add::<IN, OUT, 3>(s_base, q_base, xp, xsp, yp),
            }
            break;
        }
    }
}

#[inline(always)]
fn add_slice(dst: &mut [f32], src: &[f32]) {
    let n = dst.len();
    let mut i = 0;
    // SAFETY: Slice `len = dst.len().min(src.len())` bounds every 4-lane SIMD and scalar tail access.
    unsafe {
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        while i + 16 <= n {
            v128_store(dp.add(i).cast(), f32x4_add(v128_load(dp.add(i).cast()), v128_load(sp.add(i).cast())));
            v128_store(dp.add(i + 4).cast(), f32x4_add(v128_load(dp.add(i + 4).cast()), v128_load(sp.add(i + 4).cast())));
            v128_store(dp.add(i + 8).cast(), f32x4_add(v128_load(dp.add(i + 8).cast()), v128_load(sp.add(i + 8).cast())));
            v128_store(dp.add(i + 12).cast(), f32x4_add(v128_load(dp.add(i + 12).cast()), v128_load(sp.add(i + 12).cast())));
            i += 16;
        }
    }
    while i < n {
        dst[i] += src[i];
        i += 1;
    }
}

#[inline(never)]
fn add_bias_bytes(y: &mut [f32], n_tokens: usize, out_dim: usize, w: &[u8], b_off: usize) {
    let b_ptr = w[b_off..b_off + out_dim * 4].as_ptr();
    for t in 0..n_tokens {
        let row = &mut y[t * out_dim..(t + 1) * out_dim];
        let mut i = 0;
        // SAFETY: Release `assert!` verified `out_dim % 4 == 0`, `y.len() >= n_tokens * out_dim`, and `w[b_off..b_off + out_dim * 4]` is in bounds.
        unsafe {
            let rp = row.as_mut_ptr();
            while i + 4 <= out_dim {
                let bv = v128_load(b_ptr.add(i * 4).cast());
                let rv = v128_load(rp.add(i).cast());
                v128_store(rp.add(i).cast(), f32x4_add(rv, bv));
                i += 4;
            }
        }
        while i < out_dim {
            row[i] += read_f32_le(w, b_off + i * 4);
            i += 1;
        }
    }
}

#[inline(always)]
fn dot_simd<const N: usize>(a: *const f32, b: *const f32) -> f32 {
    const { assert!(N % 16 == 0) };
    let mut s0 = f32x4_splat(0.0);
    let mut s1 = f32x4_splat(0.0);
    let mut s2 = f32x4_splat(0.0);
    let mut s3 = f32x4_splat(0.0);
    // SAFETY: Caller guarantees `a` and `b` are each readable for `N` contiguous `f32` elements (`N % 4 == 0`).
    unsafe {
        for j in (0..N).step_by(16) {
            s0 = f32x4_relaxed_madd(v128_load(a.add(j).cast()), v128_load(b.add(j).cast()), s0);
            s1 = f32x4_relaxed_madd(v128_load(a.add(j + 4).cast()), v128_load(b.add(j + 4).cast()), s1);
            s2 = f32x4_relaxed_madd(v128_load(a.add(j + 8).cast()), v128_load(b.add(j + 8).cast()), s2);
            s3 = f32x4_relaxed_madd(v128_load(a.add(j + 12).cast()), v128_load(b.add(j + 12).cast()), s3);
        }
    }
    let s = f32x4_add(f32x4_add(s0, s1), f32x4_add(s2, s3));
    (f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s))
        + (f32x4_extract_lane::<2>(s) + f32x4_extract_lane::<3>(s))
}

#[inline(never)]
fn rms_norm_rows<const N: usize>(w: &[u8], norm_off: usize, x: &[f32], n_rows: usize, y: &mut [f32]) {
    const { assert!(N % 16 == 0) };
    let gp = w[norm_off..norm_off + N * 4].as_ptr();
    for r in 0..n_rows {
        let xp = x[r * N..].as_ptr();
        let yp = y[r * N..].as_mut_ptr();
        let ss = dot_simd::<N>(xp, xp);
        let inv = f32x4_splat((ss / (N as f32) + EPS).sqrt().recip());
        // SAFETY: Compile-time and release `assert!` verified `N % 8 == 0`, `x.len() >= n_rows * N`, `y.len() >= n_rows * N`, and `w[norm_off..norm_off + N * 4]` is in bounds.
        unsafe {
            for j in (0..N).step_by(4) {
                let xv = v128_load(xp.add(j).cast());
                let gv = v128_load(gp.add(j * 4).cast());
                v128_store(yp.add(j).cast(), f32x4_mul(f32x4_mul(xv, inv), gv));
            }
        }
    }
}

#[cfg(feature = "c3-mini")]
#[inline(never)]
fn rms_norm_prepare_qt_i16<const N: usize>(w: &[u8], norm_off: usize, x: &[f32], n: usize, qt: &mut QuantTile) {
    const { assert!(N % 64 == 0 && N <= FF) };
    assert!(n <= TILE && x.len() >= n * N);
    let ng = N >> 6;
    let gp = w[norm_off..norm_off + N * 4].as_ptr();
    let mut row_buf = [0.0f32; N];
    let rp = row_buf.as_mut_ptr();
    for t in 0..n {
        let xp = x[t * N..].as_ptr();
        let ss = dot_simd::<N>(xp, xp);
        let inv = f32x4_splat((ss / (N as f32) + EPS).sqrt().recip());
        let mut m0 = f32x4_splat(0.0);
        let mut m1 = f32x4_splat(0.0);
        let mut m2 = f32x4_splat(0.0);
        let mut m3 = f32x4_splat(0.0);
        // SAFETY: Compile-time and release `assert!` verified `N % 64 == 0`, `N <= FF`, `n <= TILE`, `x.len() >= n * N`, and `w[norm_off..norm_off + N * 4]` is in bounds.
        unsafe {
            for j in (0..N).step_by(16) {
                let y0 = f32x4_mul(f32x4_mul(v128_load(xp.add(j).cast()), inv), v128_load(gp.add(j * 4).cast()));
                let y1 = f32x4_mul(f32x4_mul(v128_load(xp.add(j + 4).cast()), inv), v128_load(gp.add((j + 4) * 4).cast()));
                let y2 = f32x4_mul(f32x4_mul(v128_load(xp.add(j + 8).cast()), inv), v128_load(gp.add((j + 8) * 4).cast()));
                let y3 = f32x4_mul(f32x4_mul(v128_load(xp.add(j + 12).cast()), inv), v128_load(gp.add((j + 12) * 4).cast()));
                v128_store(rp.add(j).cast(), y0);
                v128_store(rp.add(j + 4).cast(), y1);
                v128_store(rp.add(j + 8).cast(), y2);
                v128_store(rp.add(j + 12).cast(), y3);
                m0 = f32x4_pmax(m0, f32x4_abs(y0));
                m1 = f32x4_pmax(m1, f32x4_abs(y1));
                m2 = f32x4_pmax(m2, f32x4_abs(y2));
                m3 = f32x4_pmax(m3, f32x4_abs(y3));
            }
            let mv = f32x4_pmax(f32x4_pmax(m0, m1), f32x4_pmax(m2, m3));
            let max_abs = f32x4_extract_lane::<0>(mv)
                .max(f32x4_extract_lane::<1>(mv))
                .max(f32x4_extract_lane::<2>(mv))
                .max(f32x4_extract_lane::<3>(mv));
            let scale = max_abs / 32767.0;
            *qt.scales.as_mut_ptr().add(t) = scale;
            let q_inv = f32x4_splat(if scale > 0.0 { scale.recip() } else { 0.0 });
            let vp = qt.vals.as_mut_ptr().add(t * 64);
            for g in 0..ng {
                let sp = rp.add(g * 64);
                let dp = vp.add(g * QT_GRP_STRIDE);
                macro_rules! quant8 {
                    ($k:expr) => {{
                        let a = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(sp.add($k).cast()), q_inv)));
                        let b = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(sp.add($k + 4).cast()), q_inv)));
                        v128_store(dp.add($k).cast(), i16x8_narrow_i32x4(a, b));
                    }};
                }
                quant8!(0);
                quant8!(8);
                quant8!(16);
                quant8!(24);
                quant8!(32);
                quant8!(40);
                quant8!(48);
                quant8!(56);
            }
        }
    }
}

#[cfg(feature = "c3-mini")]
#[inline(always)]
fn rms_norm_prepare_qt_at<const N: usize>(w: &[u8], norm_off: usize, x: &[f32], n: usize, t_off: usize, qt: &mut QuantTile) {
    const { assert!(N % 64 == 0 && N <= FF) };
    assert!(t_off + n <= TILE && x.len() >= n * N);
    let ng = N >> 6;
    let gp = w[norm_off..norm_off + N * 4].as_ptr();
    let mut row_buf = [0.0f32; N];
    let rp = row_buf.as_mut_ptr();
    for t in 0..n {
        let xp = x[t * N..].as_ptr();
        let ss = dot_simd::<N>(xp, xp);
        let inv = f32x4_splat((ss / (N as f32) + EPS).sqrt().recip());
        let mut m0 = f32x4_splat(0.0);
        let mut m1 = f32x4_splat(0.0);
        let mut m2 = f32x4_splat(0.0);
        let mut m3 = f32x4_splat(0.0);
        // SAFETY: Compile-time and release `assert!` verified `N % 64 == 0`, `N <= FF`, `t_off + n <= TILE`, `x.len() >= n * N`, and `w[norm_off..norm_off + N * 4]` is in bounds.
        unsafe {
            for j in (0..N).step_by(16) {
                let y0 = f32x4_mul(f32x4_mul(v128_load(xp.add(j).cast()), inv), v128_load(gp.add(j * 4).cast()));
                let y1 = f32x4_mul(f32x4_mul(v128_load(xp.add(j + 4).cast()), inv), v128_load(gp.add((j + 4) * 4).cast()));
                let y2 = f32x4_mul(f32x4_mul(v128_load(xp.add(j + 8).cast()), inv), v128_load(gp.add((j + 8) * 4).cast()));
                let y3 = f32x4_mul(f32x4_mul(v128_load(xp.add(j + 12).cast()), inv), v128_load(gp.add((j + 12) * 4).cast()));
                v128_store(rp.add(j).cast(), y0);
                v128_store(rp.add(j + 4).cast(), y1);
                v128_store(rp.add(j + 8).cast(), y2);
                v128_store(rp.add(j + 12).cast(), y3);
                m0 = f32x4_pmax(m0, f32x4_abs(y0));
                m1 = f32x4_pmax(m1, f32x4_abs(y1));
                m2 = f32x4_pmax(m2, f32x4_abs(y2));
                m3 = f32x4_pmax(m3, f32x4_abs(y3));
            }
            let mv = f32x4_pmax(f32x4_pmax(m0, m1), f32x4_pmax(m2, m3));
            let max_abs = f32x4_extract_lane::<0>(mv)
                .max(f32x4_extract_lane::<1>(mv))
                .max(f32x4_extract_lane::<2>(mv))
                .max(f32x4_extract_lane::<3>(mv));
            let (scale, inv_s) = if max_abs > 1e-30 { (max_abs / 8191.0, 8191.0 / max_abs) } else { (0.0, 0.0) };
            *qt.scales.as_mut_ptr().add(t_off + t) = scale;
            let q_inv = f32x4_splat(inv_s);
            let vp = (qt.vals.as_mut_ptr() as *mut u8).add((t_off + t) * 128);
            for g in 0..ng {
                quant64_2u7(rp.add(g * 64), vp.add(g * (QT_GRP_STRIDE * 2)), q_inv);
            }
        }
    }
}

#[cfg(feature = "c3-mini")]
#[inline(never)]
fn rms_norm_prepare_qt<const N: usize>(w: &[u8], norm_off: usize, x: &[f32], n: usize, qt: &mut QuantTile) {
    rms_norm_prepare_qt_at::<N>(w, norm_off, x, n, 0, qt);
}

fn rms_norm_inplace_head(w: &[u8], norm_off: usize, head: &mut [f32], scale_mult: f32) {
    let gp = w[norm_off..norm_off + HEAD_DIM * 4].as_ptr();
    let hp = head.as_mut_ptr();
    let ss = dot_simd::<HEAD_DIM>(hp, hp);
    let inv = f32x4_splat((ss / (HEAD_DIM as f32) + EPS).sqrt().recip() * scale_mult);
    // SAFETY: Release `assert!` verified `head.len() >= HEAD_DIM` and `w[norm_off..norm_off + HEAD_DIM * 4]` is in bounds.
    unsafe {
        for j in (0..HEAD_DIM).step_by(4) {
            let xv = v128_load(hp.add(j).cast());
            let gv = v128_load(gp.add(j * 4).cast());
            v128_store(hp.add(j).cast(), f32x4_mul(f32x4_mul(xv, inv), gv));
        }
    }
}

#[cfg(feature = "c3-mini")]
#[inline(always)]
fn rms_norm_rope_head_copy(
    w: &[u8],
    norm_off: usize,
    src_head: &[f32],
    dst_head: &mut [f32],
    cos_h: &[f32],
    sin_h: &[f32],
    scale_mult: f32,
) {
    let half = HEAD_DIM / 2;
    assert!(src_head.len() >= HEAD_DIM && dst_head.len() >= HEAD_DIM && cos_h.len() >= half && sin_h.len() >= half);
    let gp = w[norm_off..norm_off + HEAD_DIM * 4].as_ptr();
    let sp = src_head.as_ptr();
    let dp = dst_head.as_mut_ptr();
    let cp = cos_h.as_ptr();
    let snp = sin_h.as_ptr();
    let ss = dot_simd::<HEAD_DIM>(sp, sp);
    let inv = f32x4_splat((ss / (HEAD_DIM as f32) + EPS).sqrt().recip() * scale_mult);
    // SAFETY: Release `assert!` verified `src_head`, `dst_head >= HEAD_DIM`, `cos_h`/`sin_h >= HEAD_DIM / 2`, and `w[norm_off..norm_off + HEAD_DIM * 4]` is in bounds.
    unsafe {
        for j in (0..half).step_by(4) {
            let x1 = f32x4_mul(
                f32x4_mul(v128_load(sp.add(j).cast()), inv),
                v128_load(gp.add(j * 4).cast()),
            );
            let x2 = f32x4_mul(
                f32x4_mul(v128_load(sp.add(j + half).cast()), inv),
                v128_load(gp.add((j + half) * 4).cast()),
            );
            let c = v128_load(cp.add(j).cast());
            let s = v128_load(snp.add(j).cast());
            v128_store(dp.add(j).cast(), f32x4_sub(f32x4_mul(x1, c), f32x4_mul(x2, s)));
            v128_store(dp.add(j + half).cast(), f32x4_relaxed_madd(x1, s, f32x4_mul(x2, c)));
        }
    }
}

// --- Quantization & Matmul Kernels (FP16, Q8_G64, Q6_G64) ---

const QT_GRP_STRIDE: usize = (TILE + 1) * 64; // 2112 i16s = 4224 B (0x1080)

struct QuantTile {
    vals: Vec<i16>,
    scales: [f32; TILE + 4],
    #[cfg(feature = "c3-small-1w")]
    gsums: Vec<f32>,
}

impl QuantTile {
    fn new() -> Self {
        Self {
            vals: vec![0i16; (FF / 64) * QT_GRP_STRIDE],
            scales: [0.0; TILE + 4],
            #[cfg(feature = "c3-small-1w")]
            gsums: vec![0.0; (FF / 64) * TILE],
        }
    }

    #[inline(never)]
    fn prepare(&mut self, in_dim: usize, x: &[f32], n: usize) {
        assert!(in_dim % 64 == 0 && in_dim <= FF && n <= TILE && x.len() >= n * in_dim);
        let ng = in_dim >> 6;
        for t in 0..n {
            let mut m0 = f32x4_splat(0.0);
            let mut m1 = f32x4_splat(0.0);
            let mut m2 = f32x4_splat(0.0);
            let mut m3 = f32x4_splat(0.0);
            // SAFETY: Release `assert!` verified `in_dim % 64 == 0`, `in_dim <= FF`, `n <= TILE`, and `x.len() >= n * in_dim`.
            unsafe {
                let rp = x.as_ptr().add(t * in_dim);
                for j in (0..in_dim).step_by(16) {
                    m0 = f32x4_pmax(m0, f32x4_abs(v128_load(rp.add(j).cast())));
                    m1 = f32x4_pmax(m1, f32x4_abs(v128_load(rp.add(j + 4).cast())));
                    m2 = f32x4_pmax(m2, f32x4_abs(v128_load(rp.add(j + 8).cast())));
                    m3 = f32x4_pmax(m3, f32x4_abs(v128_load(rp.add(j + 12).cast())));
                }
                let mv = f32x4_pmax(f32x4_pmax(m0, m1), f32x4_pmax(m2, m3));
                let max_abs = f32x4_extract_lane::<0>(mv)
                    .max(f32x4_extract_lane::<1>(mv))
                    .max(f32x4_extract_lane::<2>(mv))
                    .max(f32x4_extract_lane::<3>(mv));
                let scale = max_abs / 32767.0;
                *self.scales.as_mut_ptr().add(t) = scale;
                let inv = f32x4_splat(if scale > 0.0 { scale.recip() } else { 0.0 });
                let vp = self.vals.as_mut_ptr().add(t * 64);
                for g in 0..ng {
                    let sp = rp.add(g * 64);
                    let dp = vp.add(g * QT_GRP_STRIDE);
                    #[cfg(feature = "c3-small-1w")]
                    {
                        let mut gs0 = f32x4_splat(0.0);
                        let mut gs1 = f32x4_splat(0.0);
                        let mut gs2 = f32x4_splat(0.0);
                        let mut gs3 = f32x4_splat(0.0);
                        for k in (0..64).step_by(16) {
                            gs0 = f32x4_add(gs0, v128_load(sp.add(k).cast()));
                            gs1 = f32x4_add(gs1, v128_load(sp.add(k + 4).cast()));
                            gs2 = f32x4_add(gs2, v128_load(sp.add(k + 8).cast()));
                            gs3 = f32x4_add(gs3, v128_load(sp.add(k + 12).cast()));
                        }
                        let gs = f32x4_add(f32x4_add(gs0, gs1), f32x4_add(gs2, gs3));
                        let gsum = (f32x4_extract_lane::<0>(gs) + f32x4_extract_lane::<1>(gs))
                            + (f32x4_extract_lane::<2>(gs) + f32x4_extract_lane::<3>(gs));
                        *self.gsums.as_mut_ptr().add(g * TILE + t) = gsum;
                    }
                    macro_rules! quant8 {
                        ($j:expr) => {{
                            let a = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(sp.add($j).cast()), inv)));
                            let b = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(sp.add($j + 4).cast()), inv)));
                            v128_store(dp.add($j).cast(), i16x8_narrow_i32x4(a, b));
                        }};
                    }
                    quant8!(0);
                    quant8!(8);
                    quant8!(16);
                    quant8!(24);
                    quant8!(32);
                    quant8!(40);
                    quant8!(48);
                    quant8!(56);
                }
            }
        }
    }

    #[cfg(any(feature = "c3-mini", feature = "c3-small-agg"))]
    #[inline(never)]
    fn prepare_u7(&mut self, in_dim: usize, x: &[f32], n: usize) {
        assert!(in_dim % 64 == 0 && in_dim <= FF && n <= TILE && x.len() >= n * in_dim);
        let ng = in_dim >> 6;
        for t in 0..n {
            let mut m0 = f32x4_splat(0.0);
            let mut m1 = f32x4_splat(0.0);
            let mut m2 = f32x4_splat(0.0);
            let mut m3 = f32x4_splat(0.0);
            // SAFETY: Release `assert!` verified `in_dim % 64 == 0`, `in_dim <= FF`, `n <= TILE`, and `x.len() >= n * in_dim`.
            unsafe {
                let rp = x.as_ptr().add(t * in_dim);
                for j in (0..in_dim).step_by(16) {
                    m0 = f32x4_pmax(m0, f32x4_abs(v128_load(rp.add(j).cast())));
                    m1 = f32x4_pmax(m1, f32x4_abs(v128_load(rp.add(j + 4).cast())));
                    m2 = f32x4_pmax(m2, f32x4_abs(v128_load(rp.add(j + 8).cast())));
                    m3 = f32x4_pmax(m3, f32x4_abs(v128_load(rp.add(j + 12).cast())));
                }
                let mv = f32x4_pmax(f32x4_pmax(m0, m1), f32x4_pmax(m2, m3));
                let max_abs = f32x4_extract_lane::<0>(mv)
                    .max(f32x4_extract_lane::<1>(mv))
                    .max(f32x4_extract_lane::<2>(mv))
                    .max(f32x4_extract_lane::<3>(mv));
                let (scale, inv_s) = if max_abs > 1e-30 { (max_abs / 8191.0, 8191.0 / max_abs) } else { (0.0, 0.0) };
                *self.scales.as_mut_ptr().add(t) = scale;
                let inv = f32x4_splat(inv_s);
                let vp = (self.vals.as_mut_ptr() as *mut u8).add(t * 128);
                for g in 0..ng {
                    quant64_2u7(rp.add(g * 64), vp.add(g * (QT_GRP_STRIDE * 2)), inv);
                }
            }
        }
    }

    #[cfg(feature = "c3-mini")]
    #[inline(never)]
    fn prepare_hm(&mut self, n_out: usize, q_hm: &[f32], qi_base: usize, ch: usize) {
        assert!(ch <= TILE && qi_base + ch <= n_out && q_hm.len() >= HEADS * n_out * HEAD_DIM);
        let head_stride = n_out * HEAD_DIM;
        for t in 0..ch {
            let mut m0 = f32x4_splat(0.0);
            let mut m1 = f32x4_splat(0.0);
            let mut m2 = f32x4_splat(0.0);
            let mut m3 = f32x4_splat(0.0);
            // SAFETY: Release `assert!` verified `ch <= TILE`, `qi_base + ch <= n_out`, and `q_hm.len() >= HEADS * n_out * HEAD_DIM`.
            unsafe {
                let tok_base = q_hm.as_ptr().add((qi_base + t) * HEAD_DIM);
                for h in 0..HEADS {
                    let rp = tok_base.add(h * head_stride);
                    for j in (0..HEAD_DIM).step_by(16) {
                        m0 = f32x4_pmax(m0, f32x4_abs(v128_load(rp.add(j).cast())));
                        m1 = f32x4_pmax(m1, f32x4_abs(v128_load(rp.add(j + 4).cast())));
                        m2 = f32x4_pmax(m2, f32x4_abs(v128_load(rp.add(j + 8).cast())));
                        m3 = f32x4_pmax(m3, f32x4_abs(v128_load(rp.add(j + 12).cast())));
                    }
                }
                let mv = f32x4_pmax(f32x4_pmax(m0, m1), f32x4_pmax(m2, m3));
                let max_abs = f32x4_extract_lane::<0>(mv)
                    .max(f32x4_extract_lane::<1>(mv))
                    .max(f32x4_extract_lane::<2>(mv))
                    .max(f32x4_extract_lane::<3>(mv));
                let (scale, inv_s) = if max_abs > 1e-30 { (max_abs / 8191.0, 8191.0 / max_abs) } else { (0.0, 0.0) };
                *self.scales.as_mut_ptr().add(t) = scale;
                let inv = f32x4_splat(inv_s);
                let vp = (self.vals.as_mut_ptr() as *mut u8).add(t * 128);
                for h in 0..HEADS {
                    quant64_2u7(tok_base.add(h * head_stride), vp.add(h * (QT_GRP_STRIDE * 2)), inv);
                }
            }
        }
    }

    #[cfg(feature = "c3-mini")]
    #[inline(never)]
    fn prepare_hm_paired(&mut self, n_out: usize, q_hm: &[f32], qi_base: usize, ch: usize) {
        assert!(2 * ch <= TILE && qi_base + ch <= n_out && q_hm.len() >= 2 * HEADS * n_out * HEAD_DIM);
        let head_stride = n_out * HEAD_DIM;
        for b in 0..2usize {
            let h_off = b * HEADS * head_stride;
            let t_off = b * ch;
            for t in 0..ch {
                let mut m0 = f32x4_splat(0.0);
                let mut m1 = f32x4_splat(0.0);
                let mut m2 = f32x4_splat(0.0);
                let mut m3 = f32x4_splat(0.0);
                // SAFETY: Release `assert!` verified `2 * ch <= TILE`, `qi_base + ch <= n_out`, and `q_hm.len() >= 2 * HEADS * n_out * HEAD_DIM`.
                unsafe {
                    let tok_base = q_hm.as_ptr().add(h_off + (qi_base + t) * HEAD_DIM);
                    for h in 0..HEADS {
                        let rp = tok_base.add(h * head_stride);
                        for j in (0..HEAD_DIM).step_by(16) {
                            m0 = f32x4_max(m0, f32x4_abs(v128_load(rp.add(j).cast())));
                            m1 = f32x4_max(m1, f32x4_abs(v128_load(rp.add(j + 4).cast())));
                            m2 = f32x4_max(m2, f32x4_abs(v128_load(rp.add(j + 8).cast())));
                            m3 = f32x4_max(m3, f32x4_abs(v128_load(rp.add(j + 12).cast())));
                        }
                    }
                    let mv = f32x4_max(f32x4_max(m0, m1), f32x4_max(m2, m3));
                    let max_abs = f32x4_extract_lane::<0>(mv)
                        .max(f32x4_extract_lane::<1>(mv))
                        .max(f32x4_extract_lane::<2>(mv))
                        .max(f32x4_extract_lane::<3>(mv));
                    let (scale, inv_s) = if max_abs > 1e-30 { (max_abs / 8191.0, 8191.0 / max_abs) } else { (0.0, 0.0) };
                    *self.scales.as_mut_ptr().add(t_off + t) = scale;
                    let inv = f32x4_splat(inv_s);
                    let vp = (self.vals.as_mut_ptr() as *mut u8).add((t_off + t) * 128);
                    for h in 0..HEADS {
                        quant64_2u7(tok_base.add(h * head_stride), vp.add(h * (QT_GRP_STRIDE * 2)), inv);
                    }
                }
            }
        }
    }
}

/// On-the-fly FP16 matmul + bias for arbitrary in_dim (handles IN=11, 48, 512, 768, 2048, 3072).
#[inline(never)]
fn fp16_mat_bias(
    w: &[u8],
    w_off: usize,
    b_off: usize,
    in_dim: usize,
    out_dim: usize,
    x: &[f32],
    n: usize,
    y: &mut [f32],
    add: bool,
) {
    let row_bytes = in_dim * 2;
    assert!(w.len() >= w_off + out_dim * row_bytes && w.len() >= b_off + out_dim * 4);
    assert!(x.len() >= n * in_dim && y.len() >= n * out_dim);
    // SAFETY: Release `assert!` verified `w`, `x`, and `y` cover `out_dim x in_dim`, `n x in_dim`, and `n x out_dim` respectively.
    let w_base = unsafe { w.as_ptr().add(w_off) };
    // SAFETY: Release `assert!` verified `w`, `x`, and `y` cover `out_dim x in_dim`, `n x in_dim`, and `n x out_dim` respectively.
    let b_base = unsafe { w.as_ptr().add(b_off) };
    if in_dim % 16 == 0 {
        let mut token = 0;
        while token < n {
            let rem = n - token;
            // SAFETY: Release `assert!` verified `w`, `x`, and `y` cover `out_dim x in_dim`, `n x in_dim`, and `n x out_dim` respectively.
            unsafe {
                let xp = x.as_ptr().add(token * in_dim);
                let yp = y.as_mut_ptr().add(token * out_dim);
                if rem >= 16 {
                    fp16_tile_quads::<4>(w_base, b_base, xp, in_dim, out_dim, yp, add);
                    token += 16;
                } else if rem >= 8 {
                    fp16_tile_quads::<2>(w_base, b_base, xp, in_dim, out_dim, yp, add);
                    token += 8;
                } else if rem >= 4 {
                    fp16_tile_quads::<1>(w_base, b_base, xp, in_dim, out_dim, yp, add);
                    token += 4;
                } else {
                    match rem {
                        1 => fp16_tile_16::<1>(w_base, b_base, xp, in_dim, out_dim, yp, add),
                        2 => fp16_tile_16::<2>(w_base, b_base, xp, in_dim, out_dim, yp, add),
                        _ => fp16_tile_16::<3>(w_base, b_base, xp, in_dim, out_dim, yp, add),
                    }
                    break;
                }
            }
        }
    } else if in_dim == FRAME_IN {
        for t in 0..n {
            // SAFETY: Release `assert!` verified `w`, `x`, and `y` cover `out_dim x in_dim`, `n x in_dim`, and `n x out_dim` respectively.
            unsafe {
                let xp = x.as_ptr().add(t * FRAME_IN);
                let yp = y.as_mut_ptr().add(t * out_dim);
                let x0 = v128_load(xp.cast());
                let x1 = v128_load(xp.add(4).cast());
                let x2 = f32x4(*xp.add(8), *xp.add(9), *xp.add(10), 0.0);
                for r in 0..out_dim {
                    let wp = w_base.add(r * 22);
                    let w0 = f16x4_load_to_f32x4(wp);
                    let w1 = f16x4_load_to_f32x4(wp.add(8));
                    let h2_lo = v128_load32_zero(wp.add(16).cast());
                    let h2_hi = u16::from_le_bytes(*(wp.add(20) as *const [u8; 2]));
                    let w2 = f16x4_vec_to_f32x4(i16x8_replace_lane::<2>(h2_lo, h2_hi as i16));
                    let sum_v = f32x4_add(
                        f32x4_add(f32x4_mul(w0, x0), f32x4_mul(w1, x1)),
                        f32x4_mul(w2, x2),
                    );
                    let dot = (f32x4_extract_lane::<0>(sum_v) + f32x4_extract_lane::<1>(sum_v))
                        + (f32x4_extract_lane::<2>(sum_v) + f32x4_extract_lane::<3>(sum_v));
                    let bias = f32::from_le_bytes(*(b_base.add(r * 4) as *const [u8; 4]));
                    if add {
                        *yp.add(r) += dot + bias;
                    } else {
                        *yp.add(r) = dot + bias;
                    }
                }
            }
        }
    } else {
        for t in 0..n {
            // SAFETY: Release `assert!` verified `w`, `x`, and `y` cover `out_dim x in_dim`, `n x in_dim`, and `n x out_dim` respectively.
            unsafe {
                let xp = x.as_ptr().add(t * in_dim);
                let yp = y.as_mut_ptr().add(t * out_dim);
                for r in 0..out_dim {
                    let mut sum = f32::from_le_bytes(*(b_base.add(r * 4) as *const [u8; 4]));
                    let wp = w_base.add(r * row_bytes);
                    for j in 0..in_dim {
                        let h = u16::from_le_bytes(*(wp.add(j * 2) as *const [u8; 2]));
                        sum += f16_to_f32(h) * *xp.add(j);
                    }
                    if add {
                        *yp.add(r) += sum;
                    } else {
                        *yp.add(r) = sum;
                    }
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn dot16_fp16_f32(w0: v128, w1: v128, w2: v128, w3: v128, row: *const f32) -> v128 {
    // SAFETY: Caller guarantees `row` is readable for 16 contiguous `f32` elements.
    unsafe {
        let p0 = f32x4_mul(w0, v128_load(row.cast()));
        let p1 = f32x4_mul(w1, v128_load(row.add(4).cast()));
        let p2 = f32x4_mul(w2, v128_load(row.add(8).cast()));
        let p3 = f32x4_mul(w3, v128_load(row.add(12).cast()));
        f32x4_add(f32x4_add(p0, p1), f32x4_add(p2, p3))
    }
}

fn fp16_tile_quads<const QUADS: usize>(
    w_base: *const u8,
    b_base: *const u8,
    xp: *const f32,
    in_dim: usize,
    out_dim: usize,
    yp: *mut f32,
    add: bool,
) {
    let row_bytes = in_dim * 2;
    for r in 0..out_dim {
        // SAFETY: Caller guarantees `w_base`, `b_base`, `xp`, and `yp` cover `out_dim`, `in_dim`, and `QUADS * 4` tokens.
        unsafe {
            let wp = w_base.add(r * row_bytes);
            let mut acc = [f32x4_splat(0.0); QUADS];
            for j in (0..in_dim).step_by(16) {
                let w0 = f16x4_load_to_f32x4(wp.add(j * 2));
                let w1 = f16x4_load_to_f32x4(wp.add((j + 4) * 2));
                let w2 = f16x4_load_to_f32x4(wp.add((j + 8) * 2));
                let w3 = f16x4_load_to_f32x4(wp.add((j + 12) * 2));
                for qb in 0..QUADS {
                    let bt = qb * 4;
                    let s0 = dot16_fp16_f32(w0, w1, w2, w3, xp.add(bt * in_dim + j));
                    let s1 = dot16_fp16_f32(w0, w1, w2, w3, xp.add((bt + 1) * in_dim + j));
                    let s2 = dot16_fp16_f32(w0, w1, w2, w3, xp.add((bt + 2) * in_dim + j));
                    let s3 = dot16_fp16_f32(w0, w1, w2, w3, xp.add((bt + 3) * in_dim + j));
                    acc[qb] = f32x4_add(acc[qb], hsum4_f32x4(s0, s1, s2, s3));
                }
            }
            let bias = f32x4_splat(f32::from_le_bytes(*(b_base.add(r * 4) as *const [u8; 4])));
            if add {
                for qb in 0..QUADS {
                    let v = f32x4_add(acc[qb], bias);
                    let bt = qb * 4;
                    *yp.add(bt * out_dim + r) += f32x4_extract_lane::<0>(v);
                    *yp.add((bt + 1) * out_dim + r) += f32x4_extract_lane::<1>(v);
                    *yp.add((bt + 2) * out_dim + r) += f32x4_extract_lane::<2>(v);
                    *yp.add((bt + 3) * out_dim + r) += f32x4_extract_lane::<3>(v);
                }
            } else {
                for qb in 0..QUADS {
                    let v = f32x4_add(acc[qb], bias);
                    let bt = qb * 4;
                    *yp.add(bt * out_dim + r) = f32x4_extract_lane::<0>(v);
                    *yp.add((bt + 1) * out_dim + r) = f32x4_extract_lane::<1>(v);
                    *yp.add((bt + 2) * out_dim + r) = f32x4_extract_lane::<2>(v);
                    *yp.add((bt + 3) * out_dim + r) = f32x4_extract_lane::<3>(v);
                }
            }
        }
    }
}

fn fp16_tile_16<const TOKENS: usize>(
    w_base: *const u8,
    b_base: *const u8,
    xp: *const f32,
    in_dim: usize,
    out_dim: usize,
    yp: *mut f32,
    add: bool,
) {
    let row_bytes = in_dim * 2;
    for r in 0..out_dim {
        // SAFETY: Caller guarantees `w_base`, `b_base`, `xp`, and `yp` cover `out_dim`, `in_dim`, and `TOKENS` tokens.
        unsafe {
            let wp = w_base.add(r * row_bytes);
            let mut acc = [f32x4_splat(0.0); TOKENS];
            for j in (0..in_dim).step_by(16) {
                let w0 = f16x4_load_to_f32x4(wp.add(j * 2));
                let w1 = f16x4_load_to_f32x4(wp.add((j + 4) * 2));
                let w2 = f16x4_load_to_f32x4(wp.add((j + 8) * 2));
                let w3 = f16x4_load_to_f32x4(wp.add((j + 12) * 2));
                for k in 0..TOKENS {
                    acc[k] = f32x4_add(acc[k], dot16_fp16_f32(w0, w1, w2, w3, xp.add(k * in_dim + j)));
                }
            }
            let bias = f32::from_le_bytes(*(b_base.add(r * 4) as *const [u8; 4]));
            if add {
                for k in 0..TOKENS {
                    let s = acc[k];
                    let dot = (f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s))
                        + (f32x4_extract_lane::<2>(s) + f32x4_extract_lane::<3>(s));
                    *yp.add(k * out_dim + r) += dot + bias;
                }
            } else {
                for k in 0..TOKENS {
                    let s = acc[k];
                    let dot = (f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s))
                        + (f32x4_extract_lane::<2>(s) + f32x4_extract_lane::<3>(s));
                    *yp.add(k * out_dim + r) = dot + bias;
                }
            }
        }
    }
}

#[cfg(feature = "c3-mini")]
const FP32_IN_HID: usize = 0;
#[cfg(feature = "c3-mini")]
const FP32_IN_RES: usize = FP32_IN_HID + FF * IN_WIDTH;
#[cfg(feature = "c3-mini")]
const FP32_OUT_OUT: usize = FP32_IN_RES + D * IN_WIDTH;
#[cfg(feature = "c3-mini")]
const FP32_OUT_RES: usize = FP32_OUT_OUT + OUT_WIDTH * FF;
#[cfg(feature = "c3-mini")]
const FP32_4OUT_TOTAL: usize = FP32_OUT_RES + OUT_WIDTH * D;

#[cfg(feature = "c3-mini")]
fn pack_fp16_to_fp32_4out(w: &[u8], w_off: usize, out_dim: usize, in_dim: usize, dst: &mut [f32]) {
    assert!(out_dim % 4 == 0 && in_dim % 4 == 0);
    let src_ptr = w[w_off..w_off + out_dim * in_dim * 2].as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let row_bytes = in_dim * 2;
    let mut rg = 0;
    while rg < out_dim / 4 {
        let r = rg * 4;
        // SAFETY: Release `assert!` verified `out_dim % 4 == 0`, `in_dim % 4 == 0`, `w` covers `out_dim * in_dim * 2` bytes, and `dst.len() >= out_dim * in_dim`.
        unsafe {
            let p0 = src_ptr.add(r * row_bytes);
            let p1 = src_ptr.add((r + 1) * row_bytes);
            let p2 = src_ptr.add((r + 2) * row_bytes);
            let p3 = src_ptr.add((r + 3) * row_bytes);
            let out_base = dst_ptr.add(rg * in_dim * 4);
            let mut j = 0;
            while j < in_dim {
                let a0 = f16x4_load_to_f32x4(p0.add(j * 2));
                let a1 = f16x4_load_to_f32x4(p1.add(j * 2));
                let a2 = f16x4_load_to_f32x4(p2.add(j * 2));
                let a3 = f16x4_load_to_f32x4(p3.add(j * 2));
                let t0 = i32x4_shuffle::<0, 4, 1, 5>(a0, a1);
                let t1 = i32x4_shuffle::<2, 6, 3, 7>(a0, a1);
                let t2 = i32x4_shuffle::<0, 4, 1, 5>(a2, a3);
                let t3 = i32x4_shuffle::<2, 6, 3, 7>(a2, a3);
                v128_store(out_base.add(j * 4).cast(), i32x4_shuffle::<0, 1, 4, 5>(t0, t2));
                v128_store(out_base.add((j + 1) * 4).cast(), i32x4_shuffle::<2, 3, 6, 7>(t0, t2));
                v128_store(out_base.add((j + 2) * 4).cast(), i32x4_shuffle::<0, 1, 4, 5>(t1, t3));
                v128_store(out_base.add((j + 3) * 4).cast(), i32x4_shuffle::<2, 3, 6, 7>(t1, t3));
                j += 4;
            }
        }
        rg += 1;
    }
}

#[cfg(feature = "c3-mini")]
#[inline(never)]
fn f32_mat_bias_4out<const IN: usize>(
    w_4out: &[f32],
    b_ptr: *const u8,
    out_dim: usize,
    x: &[f32],
    n: usize,
    y: &mut [f32],
    add: bool,
) {
    const { assert!(IN % 4 == 0); }
    assert!(out_dim % 4 == 0 && x.len() >= n * IN && y.len() >= n * out_dim);
    let ng4 = out_dim >> 2;
    if ng4 == 0 || n == 0 {
        return;
    }
    let blk_rg = if n <= 6 {
        ng4
    } else {
        const {
            let b = 262_144 / (IN * 16);
            if b > 1 { b } else { 1 }
        }
    };
    let w_base = w_4out.as_ptr();
    let x_base = x.as_ptr();
    let y_base = y.as_mut_ptr();
    let mut rg_start = 0;
    while rg_start < ng4 {
        let rg_end = (rg_start + blk_rg).min(ng4);
        let mut token = 0;
        while token < n {
            let rem = n - token;
            // SAFETY: Release `assert!` verified `w_4out`, `x`, and `y` cover `out_dim x IN`, `n x IN`, and `n x out_dim`; caller guarantees `b_ptr` covers `out_dim` f32s.
            let xp = unsafe { x_base.add(token * IN) };
            // SAFETY: Release `assert!` verified `w_4out`, `x`, and `y` cover `out_dim x IN`, `n x IN`, and `n x out_dim`; caller guarantees `b_ptr` covers `out_dim` f32s.
            let yp = unsafe { y_base.add(token * out_dim) };
            if rem >= 6 {
                f32_4out_tile_range::<IN, 6>(w_base, b_ptr, xp, out_dim, yp, rg_start, rg_end, add);
                token += 6;
            } else if rem >= 4 {
                f32_4out_tile_range::<IN, 4>(w_base, b_ptr, xp, out_dim, yp, rg_start, rg_end, add);
                token += 4;
            } else if rem == 3 {
                f32_4out_tile_range::<IN, 3>(w_base, b_ptr, xp, out_dim, yp, rg_start, rg_end, add);
                break;
            } else if rem == 2 {
                f32_4out_tile_range::<IN, 2>(w_base, b_ptr, xp, out_dim, yp, rg_start, rg_end, add);
                break;
            } else {
                f32_4out_tile_range::<IN, 1>(w_base, b_ptr, xp, out_dim, yp, rg_start, rg_end, add);
                break;
            }
        }
        rg_start = rg_end;
    }
}

#[cfg(feature = "c3-mini")]
#[inline(never)]
fn f32_4out_tile_range<const IN: usize, const TOKENS: usize>(
    w_base: *const f32,
    b_ptr: *const u8,
    xp: *const f32,
    out_dim: usize,
    yp: *mut f32,
    rg_start: usize,
    rg_end: usize,
    add: bool,
) {
    const { assert!(TOKENS >= 1 && TOKENS <= 6 && IN % 4 == 0); }
    let stride4 = IN * 4;
    for rg in rg_start..rg_end {
        let r = rg * 4;
        // SAFETY: Caller guarantees `w_base`, `b_ptr`, `xp`, and `yp` cover `[out_start..out_end]` x `IN` and `TOKENS` tokens.
        unsafe {
            let wp = w_base.add(rg * stride4);
            let mut acc0 = f32x4_splat(0.0);
            let mut acc1 = f32x4_splat(0.0);
            let mut acc2 = f32x4_splat(0.0);
            let mut acc3 = f32x4_splat(0.0);
            let mut acc4 = f32x4_splat(0.0);
            let mut acc5 = f32x4_splat(0.0);
            let mut j = 0;
            while j < IN {
                let w0 = v128_load(wp.add(j * 4).cast());
                let w1 = v128_load(wp.add((j + 1) * 4).cast());
                let w2 = v128_load(wp.add((j + 2) * 4).cast());
                let w3 = v128_load(wp.add((j + 3) * 4).cast());
                macro_rules! tok_acc {
                    ($k:expr, $acc:ident) => {
                        if TOKENS > $k {
                            let xv = v128_load(xp.add($k * IN + j).cast());
                            let mut a = f32x4_relaxed_madd(w0, i32x4_shuffle::<0, 0, 0, 0>(xv, xv), $acc);
                            a = f32x4_relaxed_madd(w1, i32x4_shuffle::<1, 1, 1, 1>(xv, xv), a);
                            a = f32x4_relaxed_madd(w2, i32x4_shuffle::<2, 2, 2, 2>(xv, xv), a);
                            $acc = f32x4_relaxed_madd(w3, i32x4_shuffle::<3, 3, 3, 3>(xv, xv), a);
                        }
                    };
                }
                tok_acc!(0, acc0);
                tok_acc!(1, acc1);
                tok_acc!(2, acc2);
                tok_acc!(3, acc3);
                tok_acc!(4, acc4);
                tok_acc!(5, acc5);
                j += 4;
            }
            let bias = v128_load(b_ptr.add(r * 4).cast());
            macro_rules! store_tok {
                ($k:expr, $acc:ident, $is_add:expr) => {
                    if TOKENS > $k {
                        let sum = f32x4_add($acc, bias);
                        let dst = yp.add($k * out_dim + r);
                        if $is_add {
                            v128_store(dst.cast(), f32x4_add(v128_load(dst.cast()), sum));
                        } else {
                            v128_store(dst.cast(), sum);
                        }
                    }
                };
            }
            if add {
                store_tok!(0, acc0, true);
                store_tok!(1, acc1, true);
                store_tok!(2, acc2, true);
                store_tok!(3, acc3, true);
                store_tok!(4, acc4, true);
                store_tok!(5, acc5, true);
            } else {
                store_tok!(0, acc0, false);
                store_tok!(1, acc1, false);
                store_tok!(2, acc2, false);
                store_tok!(3, acc3, false);
                store_tok!(4, acc4, false);
                store_tok!(5, acc5, false);
            }
        }
    }
}

#[cfg(feature = "c3-mini")]
#[inline(always)]
fn io_mat_bias<const IN: usize>(
    w: &[u8],
    _w_off: usize,
    b_off: usize,
    fp32_w: &[f32],
    out_dim: usize,
    x: &[f32],
    n: usize,
    y: &mut [f32],
    add: bool,
) {
    f32_mat_bias_4out::<IN>(fp32_w, w[b_off..b_off + out_dim * 4].as_ptr(), out_dim, x, n, y, add);
}

#[cfg(not(feature = "c3-mini"))]
#[inline(always)]
fn io_mat_bias<const IN: usize>(
    w: &[u8],
    w_off: usize,
    b_off: usize,
    _fp32_w: &[f32],
    out_dim: usize,
    x: &[f32],
    n: usize,
    y: &mut [f32],
    add: bool,
) {
    fp16_mat_bias(w, w_off, b_off, IN, out_dim, x, n, y, add);
}
#[inline(always)]
unsafe fn store_q_quads<const QUADS: usize>(
    yp: *mut f32,
    xsp: *const f32,
    out_dim: usize,
    r: usize,
    rem: usize,
    acc0: v128,
    acc1: v128,
    acc2: v128,
    acc3: v128,
) {
    // SAFETY: Caller guarantees `yp` is writable for `rem` tokens x 4 outputs starting at column `r`, and `xsp` is readable for `rem` scales.
    unsafe {
        for qb in 0..QUADS {
            let bt = qb * 4;
            let valid = rem - bt;
            let acc_q = match qb {
                0 => acc0,
                1 => acc1,
                2 => acc2,
                _ => acc3,
            };
            let v = f32x4_mul(acc_q, v128_load(xsp.add(bt).cast()));
            if valid >= 4 {
                *yp.add(bt * out_dim + r) = f32x4_extract_lane::<0>(v);
                *yp.add((bt + 1) * out_dim + r) = f32x4_extract_lane::<1>(v);
                *yp.add((bt + 2) * out_dim + r) = f32x4_extract_lane::<2>(v);
                *yp.add((bt + 3) * out_dim + r) = f32x4_extract_lane::<3>(v);
            } else {
                *yp.add(bt * out_dim + r) = f32x4_extract_lane::<0>(v);
                if valid >= 2 {
                    *yp.add((bt + 1) * out_dim + r) = f32x4_extract_lane::<1>(v);
                }
                if valid >= 3 {
                    *yp.add((bt + 2) * out_dim + r) = f32x4_extract_lane::<2>(v);
                }
            }
        }
    }
}

#[cfg(any(feature = "c3-mini", feature = "c3-small-agg"))]
#[inline(always)]
unsafe fn q8_blk4_tile<const IN: usize, const T: usize>(
    rs_ptr: *const u8,
    rq_ptr: *const u8,
    sw_ptr: *const i16,
    xp: *const u8,
    xsp: *const f32,
    out_dim: usize,
    yp: *mut f32,
) {
    const { assert!(IN % 64 == 0 && T >= 1 && T <= 4) };
    let ng = IN / 64;
    let mut acc0 = f32x4_splat(0.0);
    let mut acc1 = f32x4_splat(0.0);
    let mut acc2 = f32x4_splat(0.0);
    let mut acc3 = f32x4_splat(0.0);
    // SAFETY: Caller guarantees `rs_ptr`, `rq_ptr`, `sw_ptr`, `xp`, `xsp`, and `yp` cover `IN / 64` groups, 4 output rows, and `T` tokens.
    unsafe {
        for g in 0..ng {
            let w_scale_v = f16x4_load_to_f32x4(rs_ptr.add(g * 8));
            let wp_g = rq_ptr.add(g * 256);
            let wp0 = wp_g;
            let wp1 = wp_g.add(64);
            let wp2 = wp_g.add(128);
            let wp3 = wp_g.add(192);
            let xp_g = xp.add(g * (QT_GRP_STRIDE * 2));
            let sw_bias = i32x4_shl(i32x4_extend_low_i16x8(v128_load64_zero(sw_ptr.add(g * 4).cast())), 13);
            macro_rules! do_tok {
                ($t:expr, $acc:ident) => {
                    if T > $t {
                        let xp_hi = xp_g.add($t * 128);
                        let xp_lo = xp_hi.add(64);
                        macro_rules! pass_u7 {
                            ($xp_p:expr) => {{
                                let mut d0 = i32x4_splat(0);
                                let mut d1 = i32x4_splat(0);
                                let mut d2 = i32x4_splat(0);
                                let mut d3 = i32x4_splat(0);
                                macro_rules! c16 {
                                    ($c:expr) => {{
                                        let xv = v128_load($xp_p.add($c).cast());
                                        d0 = i32x4_relaxed_dot_i8x16_i7x16_add(v128_load(wp0.add($c).cast()), xv, d0);
                                        d1 = i32x4_relaxed_dot_i8x16_i7x16_add(v128_load(wp1.add($c).cast()), xv, d1);
                                        d2 = i32x4_relaxed_dot_i8x16_i7x16_add(v128_load(wp2.add($c).cast()), xv, d2);
                                        d3 = i32x4_relaxed_dot_i8x16_i7x16_add(v128_load(wp3.add($c).cast()), xv, d3);
                                    }};
                                }
                                c16!(0);
                                c16!(16);
                                c16!(32);
                                c16!(48);
                                hsum4_i32x4(d0, d1, d2, d3)
                            }};
                        }
                        let dots_hi = pass_u7!(xp_hi);
                        let dots_lo = pass_u7!(xp_lo);
                        let dots = i32x4_add(i32x4_sub(i32x4_shl(dots_hi, 7), sw_bias), dots_lo);
                        $acc = f32x4_relaxed_madd(f32x4_convert_i32x4(dots), w_scale_v, $acc);
                    }
                };
            }
            do_tok!(0, acc0);
            do_tok!(1, acc1);
            do_tok!(2, acc2);
            do_tok!(3, acc3);
        }
        v128_store(yp.cast(), f32x4_mul(acc0, f32x4_splat(*xsp)));
        if T > 1 {
            v128_store(yp.add(out_dim).cast(), f32x4_mul(acc1, f32x4_splat(*xsp.add(1))));
        }
        if T > 2 {
            v128_store(yp.add(2 * out_dim).cast(), f32x4_mul(acc2, f32x4_splat(*xsp.add(2))));
        }
        if T > 3 {
            v128_store(yp.add(3 * out_dim).cast(), f32x4_mul(acc3, f32x4_splat(*xsp.add(3))));
        }
    }
}

#[cfg(any(feature = "c3-mini", feature = "c3-small-agg"))]
#[inline(never)]
fn q8_blk4_tile_tail<const IN: usize, const T: usize>(
    rs_ptr: *const u8,
    rq_ptr: *const u8,
    sw_ptr: *const i16,
    xp: *const u8,
    xsp: *const f32,
    out_dim: usize,
    yp: *mut f32,
) {
    // SAFETY: Caller guarantees `rs_ptr`, `rq_ptr`, `sw_ptr`, `xp`, `xsp`, and `yp` cover `IN / 64` groups, 4 output rows, and `T` tokens.
    unsafe { q8_blk4_tile::<IN, T>(rs_ptr, rq_ptr, sw_ptr, xp, xsp, out_dim, yp) };
}

#[cfg(any(feature = "c3-mini", feature = "c3-small-agg"))]
#[inline(never)]
fn q8_blk4_mat<const IN: usize>(
    w: &[u8],
    mat_off: usize,
    sum_w: &[i16],
    sum_off: usize,
    out_dim: usize,
    qt: &QuantTile,
    n: usize,
    y: &mut [f32],
) {
    const { assert!(IN % 64 == 0) };
    assert!(out_dim % 4 == 0 && n <= TILE && y.len() >= n * out_dim);
    let ng = IN / 64;
    let blk_bytes = ng * 264;
    let nb = out_dim >> 2;
    let w_base = w[mat_off..mat_off + nb * blk_bytes].as_ptr();
    let sw_base = sum_w[sum_off..sum_off + nb * ng * 4].as_ptr();
    let xp_base = qt.vals.as_ptr() as *const u8;
    let xsp_base = qt.scales.as_ptr();
    let y_base = y.as_mut_ptr();
    for rb in 0..nb {
        let r = rb * 4;
        // SAFETY: Release `assert!` and slice indexing verified `w`, `sum_w`, `qt`, and `y` cover all `nb` 4-row blocks and `n <= TILE` tokens.
        unsafe {
            let blk = w_base.add(rb * blk_bytes);
            let rs_ptr = blk;
            let rq_ptr = blk.add(ng * 8);
            let sw_ptr = sw_base.add(rb * ng * 4);
            let mut token = 0;
            while token < n {
                let rem = n - token;
                let xp = xp_base.add(token * 128);
                let xsp = xsp_base.add(token);
                let yp = y_base.add(token * out_dim + r);
                if rem >= 4 {
                    q8_blk4_tile::<IN, 4>(rs_ptr, rq_ptr, sw_ptr, xp, xsp, out_dim, yp);
                    token += 4;
                } else {
                    match rem {
                        1 => q8_blk4_tile_tail::<IN, 1>(rs_ptr, rq_ptr, sw_ptr, xp, xsp, out_dim, yp),
                        2 => q8_blk4_tile_tail::<IN, 2>(rs_ptr, rq_ptr, sw_ptr, xp, xsp, out_dim, yp),
                        _ => q8_blk4_tile_tail::<IN, 3>(rs_ptr, rq_ptr, sw_ptr, xp, xsp, out_dim, yp),
                    }
                    break;
                }
            }
        }
    }
}

#[cfg(not(feature = "c3-mini"))]
#[inline(never)]
fn q8_mat_prepared<const IN: usize>(
    w: &[u8],
    mat_off: usize,
    out_dim: usize,
    qt: &QuantTile,
    n: usize,
    y: &mut [f32],
) {
    const { assert!(IN % 64 == 0) };
    let ng = IN / 64;
    let scales_bytes = out_dim * ng * 2;
    let q_bytes = out_dim * IN;
    let s_base = w[mat_off..mat_off + scales_bytes].as_ptr();
    let q_base = w[mat_off + scales_bytes..mat_off + scales_bytes + q_bytes].as_ptr();

    let mut token = 0;
    while token < n {
        let rem = n - token;
        // SAFETY: Release `assert!` and slice indexing verified `w`, `qt`, and `y` cover `out_dim x IN` and `n <= TILE` tokens.
        let xp = unsafe { qt.vals.as_ptr().add(token * 64) };
        let x_scales = &qt.scales[token..];
        let yp = &mut y[token * out_dim..];
        if rem >= 13 {
            let take = rem.min(16);
            q8_tile_quads::<IN, 4>(s_base, q_base, xp, x_scales, out_dim, take, yp);
            token += take;
        } else if rem >= 6 {
            let take = rem.min(8);
            q8_tile_quads::<IN, 2>(s_base, q_base, xp, x_scales, out_dim, take, yp);
            token += take;
        } else if rem >= 4 {
            q8_tile_quads::<IN, 1>(s_base, q_base, xp, x_scales, out_dim, 4, yp);
            token += 4;
        } else {
            match rem {
                1 => q8_tile_tail_1(s_base, q_base, xp, x_scales[0], IN, out_dim, yp),
                2 => q8_tile_tail::<IN, 2>(s_base, q_base, xp, x_scales, out_dim, yp),
                _ => q8_tile_tail::<IN, 3>(s_base, q_base, xp, x_scales, out_dim, yp),
            }
            break;
        }
    }
}

#[cfg(not(feature = "c3-mini"))]
fn q8_tile_quads<const IN: usize, const QUADS: usize>(
    s_base: *const u8,
    q_base: *const u8,
    xp: *const i16,
    x_scales: &[f32],
    out_dim: usize,
    rem: usize,
    y: &mut [f32],
) {
    let ng = IN / 64;
    let xsp = x_scales.as_ptr();
    let yp = y.as_mut_ptr();
    for r in 0..out_dim {
        let mut acc0 = f32x4_splat(0.0);
        let mut acc1 = f32x4_splat(0.0);
        let mut acc2 = f32x4_splat(0.0);
        let mut acc3 = f32x4_splat(0.0);
        // SAFETY: Caller guarantees `s_base`, `q_base`, `xp`, `x_scales`, and `yp` cover `out_dim x IN` and `QUADS * 4` tokens.
        unsafe {
            let rs_ptr = s_base.add(r * ng * 2);
            let rq_ptr = q_base.add(r * IN);
            let mut g = 0usize;
            macro_rules! step_g {
                ($gg:expr, $w_scale_v:expr) => {{
                    let gp_g = rq_ptr.add($gg * 64);
                    let xp_g = xp.add($gg * QT_GRP_STRIDE);
                    if QUADS == 4 {
                        let mut half = 0usize;
                        loop {
                            let gp = gp_g.add(half);
                            let xph = xp_g.add(half);
                            let q0 = v128_load(gp.cast());
                            let q1 = v128_load(gp.add(16).cast());
                            let w0 = i16x8_extend_low_i8x16(q0);
                            let w1 = i16x8_extend_high_i8x16(q0);
                            let w2 = i16x8_extend_low_i8x16(q1);
                            let w3 = i16x8_extend_high_i8x16(q1);
                            acc0 = q8_quad_half(w0, w1, w2, w3, $w_scale_v, xph, acc0);
                            acc1 = q8_quad_half(w0, w1, w2, w3, $w_scale_v, xph.add(4 * 64), acc1);
                            acc2 = q8_quad_half(w0, w1, w2, w3, $w_scale_v, xph.add(8 * 64), acc2);
                            acc3 = q8_quad_half(w0, w1, w2, w3, $w_scale_v, xph.add(12 * 64), acc3);
                            if half != 0 {
                                break;
                            }
                            half = 32;
                        }
                    } else {
                        // Half 0: weights 0..31
                        let q0 = v128_load(gp_g.cast());
                        let q1 = v128_load(gp_g.add(16).cast());
                        let w0 = i16x8_extend_low_i8x16(q0);
                        let w1 = i16x8_extend_high_i8x16(q0);
                        let w2 = i16x8_extend_low_i8x16(q1);
                        let w3 = i16x8_extend_high_i8x16(q1);
                        if QUADS == 2 {
                            acc0 = q8_quad_half(w0, w1, w2, w3, $w_scale_v, xp_g, acc0);
                            acc1 = q8_quad_half(w0, w1, w2, w3, $w_scale_v, xp_g.add(4 * 64), acc1);
                        } else {
                            acc0 = q8_quad_half(w0, w1, w2, w3, $w_scale_v, xp_g, acc0);
                        }
                        // Half 1: weights 32..63
                        let q2 = v128_load(gp_g.add(32).cast());
                        let q3 = v128_load(gp_g.add(48).cast());
                        let w4 = i16x8_extend_low_i8x16(q2);
                        let w5 = i16x8_extend_high_i8x16(q2);
                        let w6 = i16x8_extend_low_i8x16(q3);
                        let w7 = i16x8_extend_high_i8x16(q3);
                        let xp_h1 = xp_g.add(32);
                        if QUADS == 2 {
                            acc0 = q8_quad_half(w4, w5, w6, w7, $w_scale_v, xp_h1, acc0);
                            acc1 = q8_quad_half(w4, w5, w6, w7, $w_scale_v, xp_h1.add(4 * 64), acc1);
                        } else {
                            acc0 = q8_quad_half(w4, w5, w6, w7, $w_scale_v, xp_h1, acc0);
                        }
                    }
                }};
            }
            while g + 4 <= ng {
                let mut sc4 = f16x4_load_to_f32x4(rs_ptr.add(g * 2));
                for _ in 0..4 {
                    let w_scale_v = i32x4_shuffle::<0, 0, 0, 0>(sc4, sc4);
                    sc4 = i32x4_shuffle::<1, 2, 3, 0>(sc4, sc4);
                    step_g!(g, w_scale_v);
                    g += 1;
                }
            }
            while g < ng {
                let w_scale_v = f16_load1_splat_to_f32x4(rs_ptr.add(g * 2));
                step_g!(g, w_scale_v);
                g += 1;
            }
            store_q_quads::<QUADS>(yp, xsp, out_dim, r, rem, acc0, acc1, acc2, acc3);
        }
    }
}

#[cfg(not(feature = "c3-mini"))]
#[inline(never)]
fn q8_tile_tail_1(
    s_base: *const u8,
    q_base: *const u8,
    xp: *const i16,
    x_scale: f32,
    in_dim: usize,
    out_dim: usize,
    y: &mut [f32],
) {
    let ng = in_dim >> 6;
    let x_scale_v = f32x4_splat(x_scale);
    let yp = y.as_mut_ptr();
    let mut r = 0usize;
    while r + 4 <= out_dim {
        let mut acc = f32x4_splat(0.0);
        // SAFETY: Caller guarantees `s_base`, `q_base`, `xp`, and `yp` cover `out_dim x in_dim` for 1 token.
        unsafe {
            let rs0 = s_base.add(r * ng * 2);
            let rs1 = rs0.add(ng * 2);
            let rs2 = rs1.add(ng * 2);
            let rs3 = rs2.add(ng * 2);
            let rq0 = q_base.add(r * in_dim);
            let rq1 = rq0.add(in_dim);
            let rq2 = rq1.add(in_dim);
            let rq3 = rq2.add(in_dim);
            for g in 0..ng {
                let xp_g = xp.add(g * QT_GRP_STRIDE);
                let x0 = v128_load(xp_g.cast());
                let x1 = v128_load(xp_g.add(8).cast());
                let x2 = v128_load(xp_g.add(16).cast());
                let x3 = v128_load(xp_g.add(24).cast());
                let g64 = g * 64;
                let mut d0 = dot32_q8_row(x0, x1, x2, x3, rq0.add(g64));
                let mut d1 = dot32_q8_row(x0, x1, x2, x3, rq1.add(g64));
                let mut d2 = dot32_q8_row(x0, x1, x2, x3, rq2.add(g64));
                let mut d3 = dot32_q8_row(x0, x1, x2, x3, rq3.add(g64));
                let x4 = v128_load(xp_g.add(32).cast());
                let x5 = v128_load(xp_g.add(40).cast());
                let x6 = v128_load(xp_g.add(48).cast());
                let x7 = v128_load(xp_g.add(56).cast());
                d0 = i32x4_add(d0, dot32_q8_row(x4, x5, x6, x7, rq0.add(g64 + 32)));
                d1 = i32x4_add(d1, dot32_q8_row(x4, x5, x6, x7, rq1.add(g64 + 32)));
                d2 = i32x4_add(d2, dot32_q8_row(x4, x5, x6, x7, rq2.add(g64 + 32)));
                d3 = i32x4_add(d3, dot32_q8_row(x4, x5, x6, x7, rq3.add(g64 + 32)));
                let dots = hsum4_i32x4(d0, d1, d2, d3);
                let mut sc = v128_load16_lane::<0>(i16x8_splat(0), rs0.add(g * 2).cast());
                sc = v128_load16_lane::<1>(sc, rs1.add(g * 2).cast());
                sc = v128_load16_lane::<2>(sc, rs2.add(g * 2).cast());
                sc = v128_load16_lane::<3>(sc, rs3.add(g * 2).cast());
                let w_scale_v = f16x4_vec_to_f32x4(sc);
                acc = f32x4_add(acc, f32x4_mul(f32x4_convert_i32x4(dots), w_scale_v));
            }
            v128_store(yp.add(r).cast(), f32x4_mul(acc, x_scale_v));
        }
        r += 4;
    }
    while r < out_dim {
        let mut acc = f32x4_splat(0.0);
        // SAFETY: Caller guarantees `s_base`, `q_base`, `xp`, and `yp` cover `out_dim x in_dim` for 1 token.
        unsafe {
            let rs_ptr = s_base.add(r * ng * 2);
            let rq_ptr = q_base.add(r * in_dim);
            for g in 0..ng {
                let w_scale_v = f16_load1_splat_to_f32x4(rs_ptr.add(g * 2));
                let gp = rq_ptr.add(g * 64);
                let xp_g = xp.add(g * QT_GRP_STRIDE);
                let q0 = v128_load(gp.cast());
                let q1 = v128_load(gp.add(16).cast());
                let d0 = f32x4_convert_i32x4(dot32_i16x8(
                    i16x8_extend_low_i8x16(q0),
                    i16x8_extend_high_i8x16(q0),
                    i16x8_extend_low_i8x16(q1),
                    i16x8_extend_high_i8x16(q1),
                    xp_g,
                ));
                let q2 = v128_load(gp.add(32).cast());
                let q3 = v128_load(gp.add(48).cast());
                let d1 = f32x4_convert_i32x4(dot32_i16x8(
                    i16x8_extend_low_i8x16(q2),
                    i16x8_extend_high_i8x16(q2),
                    i16x8_extend_low_i8x16(q3),
                    i16x8_extend_high_i8x16(q3),
                    xp_g.add(32),
                ));
                acc = f32x4_add(acc, f32x4_mul(f32x4_add(d0, d1), w_scale_v));
            }
            let t = f32x4_add(acc, i32x4_shuffle::<2, 3, 0, 1>(acc, acc));
            *yp.add(r) = (f32x4_extract_lane::<0>(t) + f32x4_extract_lane::<1>(t)) * x_scale;
        }
        r += 1;
    }
}

#[cfg(not(feature = "c3-mini"))]
#[inline(never)]
fn q8_tile_tail<const IN: usize, const REM: usize>(
    s_base: *const u8,
    q_base: *const u8,
    xp: *const i16,
    x_scales: &[f32],
    out_dim: usize,
    y: &mut [f32],
) {
    const { assert!(REM == 2 || REM == 3) };
    let ng = IN / 64;
    let xsp = x_scales.as_ptr();
    let yp = y.as_mut_ptr();
    for r in 0..out_dim {
        let mut acc0 = f32x4_splat(0.0);
        let mut acc1 = f32x4_splat(0.0);
        let mut acc2 = f32x4_splat(0.0);
        // SAFETY: Caller guarantees `s_base`, `q_base`, `xp`, `x_scales`, and `yp` cover `out_dim x IN` and `REM` tokens.
        unsafe {
            let rs_ptr = s_base.add(r * ng * 2);
            let rq_ptr = q_base.add(r * IN);
            let mut g = 0usize;
            macro_rules! step_g {
                ($gg:expr, $w_scale_v:expr) => {{
                    let gp = rq_ptr.add($gg * 64);
                    let xp_g = xp.add($gg * QT_GRP_STRIDE);
                    // Half 0
                    let q0 = v128_load(gp.cast());
                    let q1 = v128_load(gp.add(16).cast());
                    let w0 = i16x8_extend_low_i8x16(q0);
                    let w1 = i16x8_extend_high_i8x16(q0);
                    let w2 = i16x8_extend_low_i8x16(q1);
                    let w3 = i16x8_extend_high_i8x16(q1);
                    let d0_0 = f32x4_convert_i32x4(dot32_i16x8(w0, w1, w2, w3, xp_g));
                    let d1_0 = f32x4_convert_i32x4(dot32_i16x8(w0, w1, w2, w3, xp_g.add(64)));
                    acc0 = f32x4_add(acc0, f32x4_mul(d0_0, $w_scale_v));
                    acc1 = f32x4_add(acc1, f32x4_mul(d1_0, $w_scale_v));
                    if REM == 3 {
                        let d2_0 = f32x4_convert_i32x4(dot32_i16x8(w0, w1, w2, w3, xp_g.add(128)));
                        acc2 = f32x4_add(acc2, f32x4_mul(d2_0, $w_scale_v));
                    }
                    // Half 1
                    let q2 = v128_load(gp.add(32).cast());
                    let q3 = v128_load(gp.add(48).cast());
                    let w4 = i16x8_extend_low_i8x16(q2);
                    let w5 = i16x8_extend_high_i8x16(q2);
                    let w6 = i16x8_extend_low_i8x16(q3);
                    let w7 = i16x8_extend_high_i8x16(q3);
                    let xp_h1 = xp_g.add(32);
                    let d0_1 = f32x4_convert_i32x4(dot32_i16x8(w4, w5, w6, w7, xp_h1));
                    let d1_1 = f32x4_convert_i32x4(dot32_i16x8(w4, w5, w6, w7, xp_h1.add(64)));
                    acc0 = f32x4_add(acc0, f32x4_mul(d0_1, $w_scale_v));
                    acc1 = f32x4_add(acc1, f32x4_mul(d1_1, $w_scale_v));
                    if REM == 3 {
                        let d2_1 = f32x4_convert_i32x4(dot32_i16x8(w4, w5, w6, w7, xp_h1.add(128)));
                        acc2 = f32x4_add(acc2, f32x4_mul(d2_1, $w_scale_v));
                    }
                }};
            }
            while g + 4 <= ng {
                let mut sc4 = f16x4_load_to_f32x4(rs_ptr.add(g * 2));
                for _ in 0..4 {
                    let w_scale_v = i32x4_shuffle::<0, 0, 0, 0>(sc4, sc4);
                    sc4 = i32x4_shuffle::<1, 2, 3, 0>(sc4, sc4);
                    step_g!(g, w_scale_v);
                    g += 1;
                }
            }
            while g < ng {
                let w_scale_v = f16_load1_splat_to_f32x4(rs_ptr.add(g * 2));
                step_g!(g, w_scale_v);
                g += 1;
            }
            let lo = v128_load64_zero(xsp.cast());
            let xs = if REM == 3 {
                v128_load32_lane::<2>(lo, xsp.add(2).cast())
            } else {
                lo
            };
            let sums = if REM == 2 {
                hsum2_f32x4(acc0, acc1)
            } else {
                hsum4_f32x4(acc0, acc1, acc2, f32x4_splat(0.0))
            };
            let v = f32x4_mul(sums, xs);
            *yp.add(r) = f32x4_extract_lane::<0>(v);
            *yp.add(out_dim + r) = f32x4_extract_lane::<1>(v);
            if REM == 3 {
                *yp.add(2 * out_dim + r) = f32x4_extract_lane::<2>(v);
            }
        }
    }
}

/// Split-plane Q6_G64 matmul using 16/8/4-token SIMD tiling.
#[inline(never)]
fn q6_mat_prepared(
    w: &[u8],
    mat_off: usize,
    in_dim: usize,
    out_dim: usize,
    qt: &QuantTile,
    n: usize,
    y: &mut [f32],
) {
    assert!(in_dim % 64 == 0 && y.len() >= n * out_dim);
    let ng = in_dim >> 6;
    let scales_bytes = out_dim * ng * 2;
    let low4_bytes = out_dim * (in_dim >> 1);
    let _high2_bytes = out_dim * (in_dim >> 2);
    assert!(w.len() >= mat_off + scales_bytes + low4_bytes + _high2_bytes);
    // SAFETY: Release `assert!` and slice indexing verified `w`, `qt`, and `y` cover `out_dim x in_dim` and `n <= TILE` tokens.
    let s_base = unsafe { w.as_ptr().add(mat_off) };
    // SAFETY: Release `assert!` and slice indexing verified `w`, `qt`, and `y` cover `out_dim x in_dim` and `n <= TILE` tokens.
    let l_base = unsafe { s_base.add(scales_bytes) };
    // SAFETY: Release `assert!` and slice indexing verified `w`, `qt`, and `y` cover `out_dim x in_dim` and `n <= TILE` tokens.
    let h_base = unsafe { l_base.add(low4_bytes) };

    let mut token = 0;
    while token < n {
        let rem = n - token;
        // SAFETY: Release `assert!` and slice indexing verified `w`, `qt`, and `y` cover `out_dim x in_dim` and `n <= TILE` tokens.
        let xp = unsafe { qt.vals.as_ptr().add(token * 64) };
        let x_scales = &qt.scales[token..];
        let yp = &mut y[token * out_dim..];
        if rem >= 13 {
            let take = rem.min(16);
            q6_tile_quads::<4>(s_base, l_base, h_base, xp, x_scales, in_dim, out_dim, take, yp);
            token += take;
        } else if rem >= 6 {
            let take = rem.min(8);
            q6_tile_quads::<2>(s_base, l_base, h_base, xp, x_scales, in_dim, out_dim, take, yp);
            token += take;
        } else if rem >= 4 {
            q6_tile_quads::<1>(s_base, l_base, h_base, xp, x_scales, in_dim, out_dim, 4, yp);
            token += 4;
        } else {
            match rem {
                1 => q6_tile_tail_1(s_base, l_base, h_base, xp, x_scales[0], in_dim, out_dim, yp),
                2 => q6_tile_tail::<2>(s_base, l_base, h_base, xp, x_scales, in_dim, out_dim, yp),
                _ => q6_tile_tail::<3>(s_base, l_base, h_base, xp, x_scales, in_dim, out_dim, yp),
            }
            break;
        }
    }
}

fn q6_tile_quads<const QUADS: usize>(
    s_base: *const u8,
    l_base: *const u8,
    h_base: *const u8,
    xp: *const i16,
    x_scales: &[f32],
    in_dim: usize,
    out_dim: usize,
    rem: usize,
    y: &mut [f32],
) {
    let ng = in_dim >> 6;
    let m0f = i8x16_splat(0x0f);
    let m30 = i8x16_splat(0x30);
    let bias = i8x16_splat(32);
    let xsp = x_scales.as_ptr();
    let yp = y.as_mut_ptr();
    for r in 0..out_dim {
        let mut acc0 = f32x4_splat(0.0);
        let mut acc1 = f32x4_splat(0.0);
        let mut acc2 = f32x4_splat(0.0);
        let mut acc3 = f32x4_splat(0.0);
        // SAFETY: Caller guarantees `s_base`, `l_base`, `h_base`, `xp`, `x_scales`, and `yp` cover `out_dim x in_dim` and `QUADS * 4` tokens.
        unsafe {
            let rs_ptr = s_base.add(r * ng * 2);
            let rl_ptr = l_base.add(r * (in_dim >> 1));
            let rh_ptr = h_base.add(r * (in_dim >> 2));
            let mut g = 0usize;
            macro_rules! step_g {
                ($gg:expr, $w_scale_v:expr) => {{
                    let lp = rl_ptr.add($gg * 32);
                    let hp = rh_ptr.add($gg * 16);
                    let xp_g = xp.add($gg * QT_GRP_STRIDE);
                    // Half 0: weights 0..31
                    let lo01 = v128_load(lp.cast());
                    let hi = v128_load(hp.cast());
                    let q0 = i8x16_sub(v128_or(v128_and(lo01, m0f), v128_and(i8x16_shl(hi, 4), m30)), bias);
                    let q1 = i8x16_sub(v128_or(u8x16_shr(lo01, 4), v128_and(i8x16_shl(hi, 2), m30)), bias);
                    let w0 = i16x8_extend_low_i8x16(q0);
                    let w1 = i16x8_extend_high_i8x16(q0);
                    let w2 = i16x8_extend_low_i8x16(q1);
                    let w3 = i16x8_extend_high_i8x16(q1);
                    match QUADS {
                        4 => {
                            acc0 = q8_quad_half(w0, w1, w2, w3, $w_scale_v, xp_g, acc0);
                            acc1 = q8_quad_half(w0, w1, w2, w3, $w_scale_v, xp_g.add(4 * 64), acc1);
                            acc2 = q8_quad_half(w0, w1, w2, w3, $w_scale_v, xp_g.add(8 * 64), acc2);
                            acc3 = q8_quad_half(w0, w1, w2, w3, $w_scale_v, xp_g.add(12 * 64), acc3);
                        }
                        2 => {
                            acc0 = q8_quad_half(w0, w1, w2, w3, $w_scale_v, xp_g, acc0);
                            acc1 = q8_quad_half(w0, w1, w2, w3, $w_scale_v, xp_g.add(4 * 64), acc1);
                        }
                        _ => {
                            acc0 = q8_quad_half(w0, w1, w2, w3, $w_scale_v, xp_g, acc0);
                        }
                    }
                    // Half 1: weights 32..63 (reuse hi loaded in Half 0)
                    let lo23 = v128_load(lp.add(16).cast());
                    let q2 = i8x16_sub(v128_or(v128_and(lo23, m0f), v128_and(hi, m30)), bias);
                    let q3 = i8x16_sub(v128_or(u8x16_shr(lo23, 4), v128_and(u8x16_shr(hi, 2), m30)), bias);
                    let w4 = i16x8_extend_low_i8x16(q2);
                    let w5 = i16x8_extend_high_i8x16(q2);
                    let w6 = i16x8_extend_low_i8x16(q3);
                    let w7 = i16x8_extend_high_i8x16(q3);
                    let xp_h1 = xp_g.add(32);
                    match QUADS {
                        4 => {
                            acc0 = q8_quad_half(w4, w5, w6, w7, $w_scale_v, xp_h1, acc0);
                            acc1 = q8_quad_half(w4, w5, w6, w7, $w_scale_v, xp_h1.add(4 * 64), acc1);
                            acc2 = q8_quad_half(w4, w5, w6, w7, $w_scale_v, xp_h1.add(8 * 64), acc2);
                            acc3 = q8_quad_half(w4, w5, w6, w7, $w_scale_v, xp_h1.add(12 * 64), acc3);
                        }
                        2 => {
                            acc0 = q8_quad_half(w4, w5, w6, w7, $w_scale_v, xp_h1, acc0);
                            acc1 = q8_quad_half(w4, w5, w6, w7, $w_scale_v, xp_h1.add(4 * 64), acc1);
                        }
                        _ => {
                            acc0 = q8_quad_half(w4, w5, w6, w7, $w_scale_v, xp_h1, acc0);
                        }
                    }
                }};
            }
            while g + 4 <= ng {
                let mut sc4 = f16x4_load_to_f32x4(rs_ptr.add(g * 2));
                for _ in 0..4 {
                    let w_scale_v = i32x4_shuffle::<0, 0, 0, 0>(sc4, sc4);
                    sc4 = i32x4_shuffle::<1, 2, 3, 0>(sc4, sc4);
                    step_g!(g, w_scale_v);
                    g += 1;
                }
            }
            while g < ng {
                let w_scale_v = f16_load1_splat_to_f32x4(rs_ptr.add(g * 2));
                step_g!(g, w_scale_v);
                g += 1;
            }
            store_q_quads::<QUADS>(yp, xsp, out_dim, r, rem, acc0, acc1, acc2, acc3);
        }
    }
}

#[inline(never)]
fn q6_tile_tail_1(
    s_base: *const u8,
    l_base: *const u8,
    h_base: *const u8,
    xp: *const i16,
    x_scale: f32,
    in_dim: usize,
    out_dim: usize,
    y: &mut [f32],
) {
    let ng = in_dim >> 6;
    let m0f = i8x16_splat(0x0f);
    let m30 = i8x16_splat(0x30);
    let bias = i8x16_splat(32);
    let yp = y.as_mut_ptr();
    for r in 0..out_dim {
        let mut acc0 = f32x4_splat(0.0);
        // SAFETY: Caller guarantees `s_base`, `l_base`, `h_base`, `xp`, and `yp` cover `out_dim x in_dim` for 1 token.
        unsafe {
            let rs_ptr = s_base.add(r * ng * 2);
            let rl_ptr = l_base.add(r * (in_dim >> 1));
            let rh_ptr = h_base.add(r * (in_dim >> 2));
            let mut g = 0usize;
            macro_rules! step_g {
                ($gg:expr, $w_scale_v:expr) => {{
                    let lp = rl_ptr.add($gg * 32);
                    let hp = rh_ptr.add($gg * 16);
                    let xp_g = xp.add($gg * QT_GRP_STRIDE);
                    let lo01 = v128_load(lp.cast());
                    let hi = v128_load(hp.cast());
                    let q0 = i8x16_sub(v128_or(v128_and(lo01, m0f), v128_and(i8x16_shl(hi, 4), m30)), bias);
                    let q1 = i8x16_sub(v128_or(u8x16_shr(lo01, 4), v128_and(i8x16_shl(hi, 2), m30)), bias);
                    let d0 = dot32_i16x8(
                        i16x8_extend_low_i8x16(q0),
                        i16x8_extend_high_i8x16(q0),
                        i16x8_extend_low_i8x16(q1),
                        i16x8_extend_high_i8x16(q1),
                        xp_g,
                    );
                    let lo23 = v128_load(lp.add(16).cast());
                    let q2 = i8x16_sub(v128_or(v128_and(lo23, m0f), v128_and(hi, m30)), bias);
                    let q3 = i8x16_sub(v128_or(u8x16_shr(lo23, 4), v128_and(u8x16_shr(hi, 2), m30)), bias);
                    let d1 = dot32_i16x8(
                        i16x8_extend_low_i8x16(q2),
                        i16x8_extend_high_i8x16(q2),
                        i16x8_extend_low_i8x16(q3),
                        i16x8_extend_high_i8x16(q3),
                        xp_g.add(32),
                    );
                    acc0 = f32x4_relaxed_madd(f32x4_convert_i32x4(i32x4_add(d0, d1)), $w_scale_v, acc0);
                }};
            }
            while g + 4 <= ng {
                let mut sc4 = f16x4_load_to_f32x4(rs_ptr.add(g * 2));
                for _ in 0..4 {
                    let w_scale_v = i32x4_shuffle::<0, 0, 0, 0>(sc4, sc4);
                    sc4 = i32x4_shuffle::<1, 2, 3, 0>(sc4, sc4);
                    step_g!(g, w_scale_v);
                    g += 1;
                }
            }
            while g < ng {
                let w_scale_v = f16_load1_splat_to_f32x4(rs_ptr.add(g * 2));
                step_g!(g, w_scale_v);
                g += 1;
            }
            let t = f32x4_add(acc0, i32x4_shuffle::<2, 3, 0, 1>(acc0, acc0));
            *yp.add(r) = (f32x4_extract_lane::<0>(t) + f32x4_extract_lane::<1>(t)) * x_scale;
        }
    }
}

#[inline(never)]
fn q6_tile_tail<const REM: usize>(
    s_base: *const u8,
    l_base: *const u8,
    h_base: *const u8,
    xp: *const i16,
    x_scales: &[f32],
    in_dim: usize,
    out_dim: usize,
    y: &mut [f32],
) {
    const { assert!(REM == 2 || REM == 3) };
    let ng = in_dim >> 6;
    let m0f = i8x16_splat(0x0f);
    let m30 = i8x16_splat(0x30);
    let bias = i8x16_splat(32);
    let xsp = x_scales.as_ptr();
    let yp = y.as_mut_ptr();
    for r in 0..out_dim {
        let mut acc0 = f32x4_splat(0.0);
        let mut acc1 = f32x4_splat(0.0);
        let mut acc2 = f32x4_splat(0.0);
        // SAFETY: Caller guarantees `s_base`, `l_base`, `h_base`, `xp`, `x_scales`, and `yp` cover `out_dim x in_dim` and `REM` tokens.
        unsafe {
            let rs_ptr = s_base.add(r * ng * 2);
            let rl_ptr = l_base.add(r * (in_dim >> 1));
            let rh_ptr = h_base.add(r * (in_dim >> 2));
            let mut g = 0usize;
            macro_rules! step_g {
                ($gg:expr, $w_scale_v:expr) => {{
                    let lp = rl_ptr.add($gg * 32);
                    let hp = rh_ptr.add($gg * 16);
                    let xp_g = xp.add($gg * QT_GRP_STRIDE);
                    // Half 0
                    let lo01 = v128_load(lp.cast());
                    let hi = v128_load(hp.cast());
                    let q0 = i8x16_sub(v128_or(v128_and(lo01, m0f), v128_and(i8x16_shl(hi, 4), m30)), bias);
                    let q1 = i8x16_sub(v128_or(u8x16_shr(lo01, 4), v128_and(i8x16_shl(hi, 2), m30)), bias);
                    let w0 = i16x8_extend_low_i8x16(q0);
                    let w1 = i16x8_extend_high_i8x16(q0);
                    let w2 = i16x8_extend_low_i8x16(q1);
                    let w3 = i16x8_extend_high_i8x16(q1);
                    let mut d0 = dot32_i16x8(w0, w1, w2, w3, xp_g);
                    let mut d1 = dot32_i16x8(w0, w1, w2, w3, xp_g.add(64));
                    let mut d2 = if REM == 3 { dot32_i16x8(w0, w1, w2, w3, xp_g.add(128)) } else { d0 };
                    // Half 1
                    let lo23 = v128_load(lp.add(16).cast());
                    let q2 = i8x16_sub(v128_or(v128_and(lo23, m0f), v128_and(hi, m30)), bias);
                    let q3 = i8x16_sub(v128_or(u8x16_shr(lo23, 4), v128_and(u8x16_shr(hi, 2), m30)), bias);
                    let w4 = i16x8_extend_low_i8x16(q2);
                    let w5 = i16x8_extend_high_i8x16(q2);
                    let w6 = i16x8_extend_low_i8x16(q3);
                    let w7 = i16x8_extend_high_i8x16(q3);
                    let xp_h1 = xp_g.add(32);
                    d0 = i32x4_add(d0, dot32_i16x8(w4, w5, w6, w7, xp_h1));
                    d1 = i32x4_add(d1, dot32_i16x8(w4, w5, w6, w7, xp_h1.add(64)));
                    acc0 = f32x4_relaxed_madd(f32x4_convert_i32x4(d0), $w_scale_v, acc0);
                    acc1 = f32x4_relaxed_madd(f32x4_convert_i32x4(d1), $w_scale_v, acc1);
                    if REM == 3 {
                        d2 = i32x4_add(d2, dot32_i16x8(w4, w5, w6, w7, xp_h1.add(128)));
                        acc2 = f32x4_relaxed_madd(f32x4_convert_i32x4(d2), $w_scale_v, acc2);
                    }
                }};
            }
            while g + 4 <= ng {
                let mut sc4 = f16x4_load_to_f32x4(rs_ptr.add(g * 2));
                for _ in 0..4 {
                    let w_scale_v = i32x4_shuffle::<0, 0, 0, 0>(sc4, sc4);
                    sc4 = i32x4_shuffle::<1, 2, 3, 0>(sc4, sc4);
                    step_g!(g, w_scale_v);
                    g += 1;
                }
            }
            while g < ng {
                let w_scale_v = f16_load1_splat_to_f32x4(rs_ptr.add(g * 2));
                step_g!(g, w_scale_v);
                g += 1;
            }
            let lo = v128_load64_zero(xsp.cast());
            let xs = if REM == 3 {
                v128_load32_lane::<2>(lo, xsp.add(2).cast())
            } else {
                lo
            };
            let sums = if REM == 2 {
                hsum2_f32x4(acc0, acc1)
            } else {
                hsum4_f32x4(acc0, acc1, acc2, f32x4_splat(0.0))
            };
            let v = f32x4_mul(sums, xs);
            *yp.add(r) = f32x4_extract_lane::<0>(v);
            *yp.add(out_dim + r) = f32x4_extract_lane::<1>(v);
            if REM == 3 {
                *yp.add(2 * out_dim + r) = f32x4_extract_lane::<2>(v);
            }
        }
    }
}

#[inline(always)]
fn agg_q_mat_prepared<const IN: usize>(
    w: &[u8],
    mat_off: usize,
    out_dim: usize,
    qt: &QuantTile,
    n: usize,
    y: &mut [f32],
) {
    #[cfg(feature = "c3-mini")]
    {
        q6_mat_prepared(w, mat_off, IN, out_dim, qt, n, y);
    }
    #[cfg(not(feature = "c3-mini"))]
    {
        if AGG_Q6 {
            q6_mat_prepared(w, mat_off, IN, out_dim, qt, n, y);
        } else {
            q8_mat_prepared::<IN>(w, mat_off, out_dim, qt, n, y);
        }
    }
}

// --- Chronos-3 RoPE (even pairs only) & SeriesPhase (odd pairs only) ---

fn make_pair_speeds() -> [f32; HEAD_DIM / 2] {
    let mut s = [0.0f32; HEAD_DIM / 2];
    for p in 0..HEAD_DIM / 2 {
        s[p] = 1.0 / 10000.0f32.powf((2 * p) as f32 / HEAD_DIM as f32);
    }
    s
}

/// Apply precomputed (cos, sin) [HEAD_DIM/2] rotation to one head (64 floats) via 8 shuffle-free v128 ops.
#[inline(always)]
fn apply_rope_vecs(head: &mut [f32], cos_h: &[f32], sin_h: &[f32]) {
    let half = HEAD_DIM / 2;
    assert!(head.len() >= HEAD_DIM && cos_h.len() >= half && sin_h.len() >= half);
    // SAFETY: Release `assert!` verified `head.len() >= HEAD_DIM` and `cos_h`/`sin_h` have at least `HEAD_DIM / 2` elements.
    unsafe {
        let hp = head.as_mut_ptr();
        let cp = cos_h.as_ptr();
        let sp = sin_h.as_ptr();
        for j in (0..half).step_by(4) {
            let x1 = v128_load(hp.add(j).cast());
            let x2 = v128_load(hp.add(j + half).cast());
            let c = v128_load(cp.add(j).cast());
            let s = v128_load(sp.add(j).cast());
            v128_store(hp.add(j).cast(), f32x4_sub(f32x4_mul(x1, c), f32x4_mul(x2, s)));
            v128_store(hp.add(j + half).cast(), f32x4_relaxed_madd(x1, s, f32x4_mul(x2, c)));
        }
    }
}

#[cold]
#[inline(never)]
fn apply_time_rope_head_fallback(head: &mut [f32], pos: i32, speeds: &[f32; HEAD_DIM / 2]) {
    let half = HEAD_DIM / 2;
    let pf = pos as f32;
    for p in (0..half).step_by(2) {
        let (sin, cos) = (pf * speeds[p]).sin_cos();
        let x1 = head[p];
        let x2 = head[p + half];
        head[p] = x1 * cos - x2 * sin;
        head[p + half] = x2 * cos + x1 * sin;
    }
}

/// Apply Chronos-3 TimeRoPE in-place across all `HEADS` of a `[D]` token vector at signed position `pos`.
#[inline(never)]
fn apply_time_rope_token(
    tok: &mut [f32],
    pos: i32,
    rope_cos: &[f32],
    rope_sin: &[f32],
    speeds: &[f32; HEAD_DIM / 2],
) {
    let half = HEAD_DIM / 2;
    let idx = pos + 1;
    if idx >= 0 && (idx as usize) <= MAX_TOKENS {
        let off = (idx as usize) * half;
        let cos_h = &rope_cos[off..off + half];
        let sin_h = &rope_sin[off..off + half];
        for h in 0..HEADS {
            apply_rope_vecs(&mut tok[h * HEAD_DIM..(h + 1) * HEAD_DIM], cos_h, sin_h);
        }
    } else {
        for h in 0..HEADS {
            apply_time_rope_head_fallback(&mut tok[h * HEAD_DIM..(h + 1) * HEAD_DIM], pos, speeds);
        }
    }
}

/// Apply Chronos-3 TimeRoPE in-place to one head (64 floats) at signed position `pos`.
/// Only EVEN dim pairs (p = 0, 2, 4, ..., 30) are rotated; odd pairs hold (1.0, 0.0) in the table.
#[inline(always)]
fn apply_time_rope_head(
    head: &mut [f32],
    pos: i32,
    rope_cos: &[f32],
    rope_sin: &[f32],
    speeds: &[f32; HEAD_DIM / 2],
) {
    let half = HEAD_DIM / 2;
    let idx = pos + 1;
    if idx >= 0 && (idx as usize) <= MAX_TOKENS {
        let off = (idx as usize) * half;
        apply_rope_vecs(head, &rope_cos[off..off + half], &rope_sin[off..off + half]);
    } else {
        apply_time_rope_head_fallback(head, pos, speeds);
    }
}

/// Apply precomputed SeriesPhase (cos, sin) to one head (64 floats). Only ODD pairs rotate; even lanes hold (1.0, 0.0).
#[inline(always)]
fn apply_series_phase_head(head: &mut [f32], cos_h: &[f32], sin_h: &[f32]) {
    apply_rope_vecs(head, cos_h, sin_h);
}

/// Compute SeriesPhase angles [n_rows, HEADS, 32] (cos & sin) from `source` [n_rows, total_tokens, D].
fn compute_series_phase(
    w: &[u8],
    phase_off: usize,
    source: &[f32],
    n_rows: usize,
    total_tokens: usize,
    ctx_mask: &[u8],
    num_ctx_patches: usize,
    offset: usize,
    speeds: &[f32; HEAD_DIM / 2],
    out_cos: &mut [f32],
    out_sin: &mut [f32],
) {
    let half = HEAD_DIM / 2;
    let sig_base = w[phase_off..phase_off + HEADS * D * 4].as_ptr();
    for r in 0..n_rows {
        let mut count = 0u32;
        let mut re = [[0.0f32; HEAD_DIM / 2]; HEADS];
        let mut im = [[0.0f32; HEAD_DIM / 2]; HEADS];
        for s in 0..num_ctx_patches {
            if ctx_mask[r * num_ctx_patches + s] == 0 {
                continue;
            }
            count += 1;
            let tok_idx = r * total_tokens + offset + s;
            let xp = source[tok_idx * D..].as_ptr();
            let ss = dot_simd::<D>(xp, xp);
            let inv = (ss / (D as f32) + EPS).sqrt().recip();
            let delta = (s as i32 - num_ctx_patches as i32) as f32;
            let mut u = [0.0f32; HEADS];
            for h in 0..HEADS {
                // SAFETY: All accesses stay within `s.series_phase[0..n_rows * HEAD_DIM]` and `w[w_off..w_off + HEAD_DIM * 4]`.
                let sp = unsafe { sig_base.add(h * D * 4) as *const f32 };
                u[h] = dot_simd::<D>(xp, sp) * inv;
            }
            for p in (1..half).step_by(2) {
                let (sn, cs) = (delta * speeds[p]).sin_cos();
                for h in 0..HEADS {
                    re[h][p] += u[h] * cs;
                    im[h][p] += u[h] * sn;
                }
            }
        }
        let denom = (count.max(1)) as f32;
        for h in 0..HEADS {
            let base = (r * HEADS + h) * half;
            for p in 0..half {
                if p % 2 == 0 {
                    out_cos[base + p] = 1.0;
                    out_sin[base + p] = 0.0;
                } else {
                    let rv = 1.0 + re[h][p] / denom;
                    let iv = -im[h][p] / denom;
                    let r2 = rv * rv + iv * iv;
                    if r2 > 0.0 {
                        let inv_r = r2.max(f32::MIN_POSITIVE).sqrt().recip();
                        out_cos[base + p] = rv * inv_r;
                        out_sin[base + p] = iv * inv_r;
                    } else {
                        out_cos[base + p] = 1.0;
                        out_sin[base + p] = 0.0;
                    }
                }
            }
        }
    }
}

/// 4-query dot product against a single 64-float key vector (4x less K bandwidth).
#[inline(always)]
unsafe fn dot4_head64(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    kp: *const f32,
) -> (f32, f32, f32, f32) {
    // SAFETY: Caller guarantees `qp` is readable for `HEAD_DIM` f32s and `kp` is readable for `4 * HEAD_DIM` f32s.
    unsafe {
        let mut a0 = f32x4_splat(0.0);
        let mut a1 = f32x4_splat(0.0);
        let mut a2 = f32x4_splat(0.0);
        let mut a3 = f32x4_splat(0.0);
        for j in (0..HEAD_DIM).step_by(4) {
            let kv = v128_load(kp.add(j).cast());
            a0 = f32x4_relaxed_madd(v128_load(q0.add(j).cast()), kv, a0);
            a1 = f32x4_relaxed_madd(v128_load(q1.add(j).cast()), kv, a1);
            a2 = f32x4_relaxed_madd(v128_load(q2.add(j).cast()), kv, a2);
            a3 = f32x4_relaxed_madd(v128_load(q3.add(j).cast()), kv, a3);
        }
        let res = hsum4_f32x4(a0, a1, a2, a3);
        (
            f32x4_extract_lane::<0>(res),
            f32x4_extract_lane::<1>(res),
            f32x4_extract_lane::<2>(res),
            f32x4_extract_lane::<3>(res),
        )
    }
}

/// 4-query dot product against 2 consecutive 64-float key vectors (4Q x 2K, 12 XMMs, 0 spills).
#[cfg(feature = "c3-mini")]
#[inline(always)]
unsafe fn dot4x2_head64(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    k0: *const f32,
    k1: *const f32,
) -> (v128, v128) {
    // SAFETY: Caller guarantees `q0`, `q1` are readable for `HEAD_DIM` f32s and `kp` is readable for `4 * HEAD_DIM` f32s.
    unsafe {
        let mut a00 = f32x4_splat(0.0);
        let mut a01 = f32x4_splat(0.0);
        let mut a02 = f32x4_splat(0.0);
        let mut a03 = f32x4_splat(0.0);
        let mut a10 = f32x4_splat(0.0);
        let mut a11 = f32x4_splat(0.0);
        let mut a12 = f32x4_splat(0.0);
        let mut a13 = f32x4_splat(0.0);
        macro_rules! step4 {
            ($j:expr) => {{
                let kv0 = v128_load(k0.add($j).cast());
                let kv1 = v128_load(k1.add($j).cast());
                let qv0 = v128_load(q0.add($j).cast());
                a00 = f32x4_add(a00, f32x4_mul(qv0, kv0));
                a10 = f32x4_add(a10, f32x4_mul(qv0, kv1));
                let qv1 = v128_load(q1.add($j).cast());
                a01 = f32x4_add(a01, f32x4_mul(qv1, kv0));
                a11 = f32x4_add(a11, f32x4_mul(qv1, kv1));
                let qv2 = v128_load(q2.add($j).cast());
                a02 = f32x4_add(a02, f32x4_mul(qv2, kv0));
                a12 = f32x4_add(a12, f32x4_mul(qv2, kv1));
                let qv3 = v128_load(q3.add($j).cast());
                a03 = f32x4_add(a03, f32x4_mul(qv3, kv0));
                a13 = f32x4_add(a13, f32x4_mul(qv3, kv1));
            }};
        }
        for j in (0..HEAD_DIM).step_by(16) {
            step4!(j);
            step4!(j + 4);
            step4!(j + 8);
            step4!(j + 12);
        }
        (hsum4_f32x4(a00, a01, a02, a03), hsum4_f32x4(a10, a11, a12, a13))
    }
}

#[cfg(feature = "c3-mini")]
#[inline(always)]
unsafe fn dot4_head64_v(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    kp: *const f32,
) -> v128 {
    // SAFETY: Caller guarantees `kp` is readable for `4 * HEAD_DIM` f32s.
    unsafe {
        let mut a0 = f32x4_splat(0.0);
        let mut a1 = f32x4_splat(0.0);
        let mut a2 = f32x4_splat(0.0);
        let mut a3 = f32x4_splat(0.0);
        for j in (0..HEAD_DIM).step_by(8) {
            let kv0 = v128_load(kp.add(j).cast());
            a0 = f32x4_relaxed_madd(v128_load(q0.add(j).cast()), kv0, a0);
            a1 = f32x4_relaxed_madd(v128_load(q1.add(j).cast()), kv0, a1);
            a2 = f32x4_relaxed_madd(v128_load(q2.add(j).cast()), kv0, a2);
            a3 = f32x4_relaxed_madd(v128_load(q3.add(j).cast()), kv0, a3);
            let kv1 = v128_load(kp.add(j + 4).cast());
            a0 = f32x4_relaxed_madd(v128_load(q0.add(j + 4).cast()), kv1, a0);
            a1 = f32x4_relaxed_madd(v128_load(q1.add(j + 4).cast()), kv1, a1);
            a2 = f32x4_relaxed_madd(v128_load(q2.add(j + 4).cast()), kv1, a2);
            a3 = f32x4_relaxed_madd(v128_load(q3.add(j + 4).cast()), kv1, a3);
        }
        hsum4_f32x4(a0, a1, a2, a3)
    }
}

/// Zero-spill 2-query softmax + V accumulation sharing `v_heads` loads across 16-dim quarters (11-13 XMMs).
#[inline(never)]
fn softmax_and_accum_v_2q(
    scores0: &mut [f32],
    max_s0: f32,
    scores1: &mut [f32],
    max_s1: f32,
    n_active: usize,
    v_base: *const f32,
    dst0: *mut f32,
    dst1: *mut f32,
) {
    assert!(n_active <= MAX_TOKENS && scores0.len() >= n_active && scores1.len() >= n_active);
    let mut nz_e0 = [const { std::mem::MaybeUninit::<f32>::uninit() }; MAX_TOKENS + 4];
    let mut nz_e1 = [const { std::mem::MaybeUninit::<f32>::uninit() }; MAX_TOKENS + 4];
    let mut nz_vo = [const { std::mem::MaybeUninit::<u32>::uninit() }; MAX_TOKENS + 4];
    let vmax0 = f32x4_splat(max_s0);
    let vmax1 = f32x4_splat(max_s1);
    let zero = f32x4_splat(0.0);
    let mut sum_v0 = zero;
    let mut sum_v1 = zero;
    let mut nnz = 0usize;
    let n4 = n_active & !3;
    // SAFETY: Release `assert!` verified `n_active <= MAX_TOKENS` and `scores0`/`scores1` >= `n_active`; caller guarantees `v_base` covers `n_active * HEAD_DIM` f32s and `dst0`/`dst1` cover `HEAD_DIM` f32s; strict-provenance byte offsets derive from `v_base`.
    unsafe {
        let sp0 = scores0.as_ptr();
        let sp1 = scores1.as_ptr();
        let ep0 = nz_e0.as_mut_ptr().cast::<f32>();
        let ep1 = nz_e1.as_mut_ptr().cast::<f32>();
        let vo = nz_vo.as_mut_ptr().cast::<u32>();
        let offs = u32x4(0, 256, 512, 768);
        for k in (0..n4).step_by(4) {
            let e0 = fast_exp_neg_x4(f32x4_sub(v128_load(sp0.add(k).cast()), vmax0));
            let e1 = fast_exp_neg_x4(f32x4_sub(v128_load(sp1.add(k).cast()), vmax1));
            sum_v0 = f32x4_add(sum_v0, e0);
            sum_v1 = f32x4_add(sum_v1, e1);
            let m = i32x4_bitmask(f32x4_gt(f32x4_pmax(e0, e1), zero)) as u32;
            let base_vo = (k as u32) << 8;
            if m == 15 {
                let va = i32x4_add(u32x4_splat(base_vo), offs);
                v128_store(ep0.add(nnz).cast(), e0);
                v128_store(ep1.add(nnz).cast(), e1);
                v128_store(vo.add(nnz).cast(), va);
                nnz += 4;
            } else if m != 0 {
                if (m & 1) != 0 {
                    *ep0.add(nnz) = f32x4_extract_lane::<0>(e0);
                    *ep1.add(nnz) = f32x4_extract_lane::<0>(e1);
                    *vo.add(nnz) = base_vo;
                    nnz += 1;
                }
                if (m & 2) != 0 {
                    *ep0.add(nnz) = f32x4_extract_lane::<1>(e0);
                    *ep1.add(nnz) = f32x4_extract_lane::<1>(e1);
                    *vo.add(nnz) = base_vo + 256;
                    nnz += 1;
                }
                if (m & 4) != 0 {
                    *ep0.add(nnz) = f32x4_extract_lane::<2>(e0);
                    *ep1.add(nnz) = f32x4_extract_lane::<2>(e1);
                    *vo.add(nnz) = base_vo + 512;
                    nnz += 1;
                }
                if (m & 8) != 0 {
                    *ep0.add(nnz) = f32x4_extract_lane::<3>(e0);
                    *ep1.add(nnz) = f32x4_extract_lane::<3>(e1);
                    *vo.add(nnz) = base_vo + 768;
                    nnz += 1;
                }
            }
        }
    }
    let mut sum0 = (f32x4_extract_lane::<0>(sum_v0) + f32x4_extract_lane::<1>(sum_v0))
        + (f32x4_extract_lane::<2>(sum_v0) + f32x4_extract_lane::<3>(sum_v0));
    let mut sum1 = (f32x4_extract_lane::<0>(sum_v1) + f32x4_extract_lane::<1>(sum_v1))
        + (f32x4_extract_lane::<2>(sum_v1) + f32x4_extract_lane::<3>(sum_v1));
    // SAFETY: Release `assert!` verified `n_active <= MAX_TOKENS` and `scores0`/`scores1` >= `n_active`; caller guarantees `v_base` covers `n_active * HEAD_DIM` f32s and `dst0`/`dst1` cover `HEAD_DIM` f32s; strict-provenance byte offsets derive from `v_base`.
    unsafe {
        let sp0 = scores0.as_ptr();
        let sp1 = scores1.as_ptr();
        let ep0 = nz_e0.as_mut_ptr().cast::<f32>();
        let ep1 = nz_e1.as_mut_ptr().cast::<f32>();
        let vo = nz_vo.as_mut_ptr().cast::<u32>();
        for k in n4..n_active {
            let e0 = (*sp0.add(k) - max_s0).exp();
            let e1 = (*sp1.add(k) - max_s1).exp();
            sum0 += e0;
            sum1 += e1;
            if e0 > 0.0 || e1 > 0.0 {
                *ep0.add(nnz) = e0;
                *ep1.add(nnz) = e1;
                *vo.add(nnz) = (k as u32) << 8;
                nnz += 1;
            }
        }
    }
    if nnz == 0 || (sum0 <= 0.0 && sum1 <= 0.0) {
        // SAFETY: Release `assert!` verified `n_active <= MAX_TOKENS` and `scores0`/`scores1` >= `n_active`; caller guarantees `v_base` covers `n_active * HEAD_DIM` f32s and `dst0`/`dst1` cover `HEAD_DIM` f32s; strict-provenance byte offsets derive from `v_base`.
        unsafe {
            for i in (0..HEAD_DIM).step_by(4) {
                v128_store(dst0.add(i).cast(), zero);
                v128_store(dst1.add(i).cast(), zero);
            }
        }
        return;
    }
    let inv0 = f32x4_splat(if sum0 > 0.0 { sum0.recip() } else { 0.0 });
    let inv1 = f32x4_splat(if sum1 > 0.0 { sum1.recip() } else { 0.0 });
    // SAFETY: Release `assert!` verified `n_active <= MAX_TOKENS` and `scores0`/`scores1` >= `n_active`; caller guarantees `v_base` covers `n_active * HEAD_DIM` f32s and `dst0`/`dst1` cover `HEAD_DIM` f32s; strict-provenance byte offsets derive from `v_base`.
    unsafe {
        let ep0 = nz_e0.as_ptr().cast::<f32>();
        let ep1 = nz_e1.as_ptr().cast::<f32>();
        let vo = nz_vo.as_ptr().cast::<u32>();
        for qtr in 0..4 {
            let off = qtr * 16;
            let v_qtr = v_base.add(off);
            let mut a0 = zero;
            let mut a1 = zero;
            let mut a2 = zero;
            let mut a3 = zero;
            let mut b0 = zero;
            let mut b1 = zero;
            let mut b2 = zero;
            let mut b3 = zero;
            let mut i = 0;
            while i + 2 <= nnz {
                let p00 = f32x4_splat(*ep0.add(i));
                let p10 = f32x4_splat(*ep1.add(i));
                let p01 = f32x4_splat(*ep0.add(i + 1));
                let p11 = f32x4_splat(*ep1.add(i + 1));
                let vk0 = v_qtr.byte_add(*vo.add(i) as usize);
                let vk1 = v_qtr.byte_add(*vo.add(i + 1) as usize);
                let v3_0 = v128_load(vk0.add(12).cast());
                a3 = f32x4_relaxed_madd(p00, v3_0, a3);
                b3 = f32x4_relaxed_madd(p10, v3_0, b3);
                let v3_1 = v128_load(vk1.add(12).cast());
                a3 = f32x4_relaxed_madd(p01, v3_1, a3);
                b3 = f32x4_relaxed_madd(p11, v3_1, b3);
                let v2_0 = v128_load(vk0.add(8).cast());
                a2 = f32x4_relaxed_madd(p00, v2_0, a2);
                b2 = f32x4_relaxed_madd(p10, v2_0, b2);
                let v2_1 = v128_load(vk1.add(8).cast());
                a2 = f32x4_relaxed_madd(p01, v2_1, a2);
                b2 = f32x4_relaxed_madd(p11, v2_1, b2);
                let v1_0 = v128_load(vk0.add(4).cast());
                a1 = f32x4_relaxed_madd(p00, v1_0, a1);
                b1 = f32x4_relaxed_madd(p10, v1_0, b1);
                let v1_1 = v128_load(vk1.add(4).cast());
                a1 = f32x4_relaxed_madd(p01, v1_1, a1);
                b1 = f32x4_relaxed_madd(p11, v1_1, b1);
                let v0_0 = v128_load(vk0.cast());
                a0 = f32x4_relaxed_madd(p00, v0_0, a0);
                b0 = f32x4_relaxed_madd(p10, v0_0, b0);
                let v0_1 = v128_load(vk1.cast());
                a0 = f32x4_relaxed_madd(p01, v0_1, a0);
                b0 = f32x4_relaxed_madd(p11, v0_1, b0);
                i += 2;
            }
            if i < nnz {
                let p00 = f32x4_splat(*ep0.add(i));
                let p10 = f32x4_splat(*ep1.add(i));
                let vk0 = v_qtr.byte_add(*vo.add(i) as usize);
                let v3_0 = v128_load(vk0.add(12).cast());
                a3 = f32x4_relaxed_madd(p00, v3_0, a3);
                b3 = f32x4_relaxed_madd(p10, v3_0, b3);
                let v2_0 = v128_load(vk0.add(8).cast());
                a2 = f32x4_relaxed_madd(p00, v2_0, a2);
                b2 = f32x4_relaxed_madd(p10, v2_0, b2);
                let v1_0 = v128_load(vk0.add(4).cast());
                a1 = f32x4_relaxed_madd(p00, v1_0, a1);
                b1 = f32x4_relaxed_madd(p10, v1_0, b1);
                let v0_0 = v128_load(vk0.cast());
                a0 = f32x4_relaxed_madd(p00, v0_0, a0);
                b0 = f32x4_relaxed_madd(p10, v0_0, b0);
            }
            v128_store(dst0.add(off).cast(), f32x4_mul(a0, inv0));
            v128_store(dst0.add(off + 4).cast(), f32x4_mul(a1, inv0));
            v128_store(dst0.add(off + 8).cast(), f32x4_mul(a2, inv0));
            v128_store(dst0.add(off + 12).cast(), f32x4_mul(a3, inv0));
            v128_store(dst1.add(off).cast(), f32x4_mul(b0, inv1));
            v128_store(dst1.add(off + 4).cast(), f32x4_mul(b1, inv1));
            v128_store(dst1.add(off + 8).cast(), f32x4_mul(b2, inv1));
            v128_store(dst1.add(off + 12).cast(), f32x4_mul(b3, inv1));
        }
    }
}

/// Zero-spill softmax + V accumulation with SIMD non-zero compaction, 2-key unroll, and single post-multiply by inv.
#[inline(never)]
fn softmax_and_accum_v(scores: &mut [f32], max_s: f32, n_active: usize, v_base: *const f32, dst: *mut f32) {
    assert!(n_active <= MAX_TOKENS && scores.len() >= n_active);
    let mut nz_e = [const { std::mem::MaybeUninit::<f32>::uninit() }; MAX_TOKENS + 4];
    let mut nz_vo = [const { std::mem::MaybeUninit::<u32>::uninit() }; MAX_TOKENS + 4];
    let vmax = f32x4_splat(max_s);
    let zero = f32x4_splat(0.0);
    let mut sum_v = zero;
    let mut nnz = 0usize;
    let n4 = n_active & !3;
    // SAFETY: Release `assert!` verified `n_active <= MAX_TOKENS` and `scores.len() >= n_active`; caller guarantees `v_base` covers `n_active * HEAD_DIM` f32s and `dst` covers `HEAD_DIM` f32s; strict-provenance byte offsets derive from `v_base`.
    unsafe {
        let sp = scores.as_ptr();
        let ep = nz_e.as_mut_ptr().cast::<f32>();
        let vo = nz_vo.as_mut_ptr().cast::<u32>();
        let offs = u32x4(0, 256, 512, 768);
        for k in (0..n4).step_by(4) {
            let s = f32x4_sub(v128_load(sp.add(k).cast()), vmax);
            let e = fast_exp_neg_x4(s);
            sum_v = f32x4_add(sum_v, e);
            let m = i32x4_bitmask(f32x4_gt(e, zero)) as u32;
            let base_vo = (k as u32) << 8;
            if m == 15 {
                let va = i32x4_add(u32x4_splat(base_vo), offs);
                v128_store(ep.add(nnz).cast(), e);
                v128_store(vo.add(nnz).cast(), va);
                nnz += 4;
            } else if m != 0 {
                if (m & 1) != 0 {
                    *ep.add(nnz) = f32x4_extract_lane::<0>(e);
                    *vo.add(nnz) = base_vo;
                    nnz += 1;
                }
                if (m & 2) != 0 {
                    *ep.add(nnz) = f32x4_extract_lane::<1>(e);
                    *vo.add(nnz) = base_vo + 256;
                    nnz += 1;
                }
                if (m & 4) != 0 {
                    *ep.add(nnz) = f32x4_extract_lane::<2>(e);
                    *vo.add(nnz) = base_vo + 512;
                    nnz += 1;
                }
                if (m & 8) != 0 {
                    *ep.add(nnz) = f32x4_extract_lane::<3>(e);
                    *vo.add(nnz) = base_vo + 768;
                    nnz += 1;
                }
            }
        }
    }
    let mut sum = (f32x4_extract_lane::<0>(sum_v) + f32x4_extract_lane::<1>(sum_v))
        + (f32x4_extract_lane::<2>(sum_v) + f32x4_extract_lane::<3>(sum_v));
    // SAFETY: Release `assert!` verified `n_active <= MAX_TOKENS` and `scores.len() >= n_active`; caller guarantees `v_base` covers `n_active * HEAD_DIM` f32s and `dst` covers `HEAD_DIM` f32s; strict-provenance byte offsets derive from `v_base`.
    unsafe {
        let sp = scores.as_ptr();
        let ep = nz_e.as_mut_ptr().cast::<f32>();
        let vo = nz_vo.as_mut_ptr().cast::<u32>();
        for k in n4..n_active {
            let e = (*sp.add(k) - max_s).exp();
            sum += e;
            if e > 0.0 {
                *ep.add(nnz) = e;
                *vo.add(nnz) = (k as u32) << 8;
                nnz += 1;
            }
        }
    }
    if nnz == 0 || sum <= 0.0 {
        // SAFETY: Release `assert!` verified `n_active <= MAX_TOKENS` and `scores.len() >= n_active`; caller guarantees `v_base` covers `n_active * HEAD_DIM` f32s and `dst` covers `HEAD_DIM` f32s; strict-provenance byte offsets derive from `v_base`.
        unsafe {
            for i in (0..HEAD_DIM).step_by(4) {
                v128_store(dst.add(i).cast(), zero);
            }
        }
        return;
    }
    let inv = sum.recip();

    let mut lo0 = zero;
    let mut lo1 = zero;
    let mut lo2 = zero;
    let mut lo3 = zero;
    let mut lo4 = zero;
    let mut lo5 = zero;
    let mut lo6 = zero;
    let mut lo7 = zero;
    let mut hi0 = zero;
    let mut hi1 = zero;
    let mut hi2 = zero;
    let mut hi3 = zero;
    let mut hi4 = zero;
    let mut hi5 = zero;
    let mut hi6 = zero;
    let mut hi7 = zero;
    // SAFETY: Release `assert!` verified `n_active <= MAX_TOKENS` and `scores.len() >= n_active`; caller guarantees `v_base` covers `n_active * HEAD_DIM` f32s and `dst` covers `HEAD_DIM` f32s; strict-provenance byte offsets derive from `v_base`.
    unsafe {
        let ep = nz_e.as_ptr().cast::<f32>();
        let vo = nz_vo.as_ptr().cast::<u32>();
        let v_hi = v_base.add(32);
        let mut k0 = 0;
        while k0 < nnz {
            let k1 = (k0 + 64).min(nnz);
            let mut i = k0;
            while i + 2 <= k1 {
                let p0 = f32x4_splat(*ep.add(i));
                let p1 = f32x4_splat(*ep.add(i + 1));
                let vk0 = v_base.byte_add(*vo.add(i) as usize);
                let vk1 = v_base.byte_add(*vo.add(i + 1) as usize);
                lo7 = f32x4_relaxed_madd(p0, v128_load(vk0.add(28).cast()), lo7);
                lo7 = f32x4_relaxed_madd(p1, v128_load(vk1.add(28).cast()), lo7);
                lo6 = f32x4_relaxed_madd(p0, v128_load(vk0.add(24).cast()), lo6);
                lo6 = f32x4_relaxed_madd(p1, v128_load(vk1.add(24).cast()), lo6);
                lo5 = f32x4_relaxed_madd(p0, v128_load(vk0.add(20).cast()), lo5);
                lo5 = f32x4_relaxed_madd(p1, v128_load(vk1.add(20).cast()), lo5);
                lo4 = f32x4_relaxed_madd(p0, v128_load(vk0.add(16).cast()), lo4);
                lo4 = f32x4_relaxed_madd(p1, v128_load(vk1.add(16).cast()), lo4);
                lo3 = f32x4_relaxed_madd(p0, v128_load(vk0.add(12).cast()), lo3);
                lo3 = f32x4_relaxed_madd(p1, v128_load(vk1.add(12).cast()), lo3);
                lo2 = f32x4_relaxed_madd(p0, v128_load(vk0.add(8).cast()), lo2);
                lo2 = f32x4_relaxed_madd(p1, v128_load(vk1.add(8).cast()), lo2);
                lo1 = f32x4_relaxed_madd(p0, v128_load(vk0.add(4).cast()), lo1);
                lo1 = f32x4_relaxed_madd(p1, v128_load(vk1.add(4).cast()), lo1);
                lo0 = f32x4_relaxed_madd(p0, v128_load(vk0.cast()), lo0);
                lo0 = f32x4_relaxed_madd(p1, v128_load(vk1.cast()), lo0);
                i += 2;
            }
            if i < k1 {
                let p0 = f32x4_splat(*ep.add(i));
                let vk0 = v_base.byte_add(*vo.add(i) as usize);
                lo7 = f32x4_relaxed_madd(p0, v128_load(vk0.add(28).cast()), lo7);
                lo6 = f32x4_relaxed_madd(p0, v128_load(vk0.add(24).cast()), lo6);
                lo5 = f32x4_relaxed_madd(p0, v128_load(vk0.add(20).cast()), lo5);
                lo4 = f32x4_relaxed_madd(p0, v128_load(vk0.add(16).cast()), lo4);
                lo3 = f32x4_relaxed_madd(p0, v128_load(vk0.add(12).cast()), lo3);
                lo2 = f32x4_relaxed_madd(p0, v128_load(vk0.add(8).cast()), lo2);
                lo1 = f32x4_relaxed_madd(p0, v128_load(vk0.add(4).cast()), lo1);
                lo0 = f32x4_relaxed_madd(p0, v128_load(vk0.cast()), lo0);
            }
            let mut i = k0;
            while i + 2 <= k1 {
                let p0 = f32x4_splat(*ep.add(i));
                let p1 = f32x4_splat(*ep.add(i + 1));
                let vk0 = v_hi.byte_add(*vo.add(i) as usize);
                let vk1 = v_hi.byte_add(*vo.add(i + 1) as usize);
                hi7 = f32x4_relaxed_madd(p0, v128_load(vk0.add(28).cast()), hi7);
                hi7 = f32x4_relaxed_madd(p1, v128_load(vk1.add(28).cast()), hi7);
                hi6 = f32x4_relaxed_madd(p0, v128_load(vk0.add(24).cast()), hi6);
                hi6 = f32x4_relaxed_madd(p1, v128_load(vk1.add(24).cast()), hi6);
                hi5 = f32x4_relaxed_madd(p0, v128_load(vk0.add(20).cast()), hi5);
                hi5 = f32x4_relaxed_madd(p1, v128_load(vk1.add(20).cast()), hi5);
                hi4 = f32x4_relaxed_madd(p0, v128_load(vk0.add(16).cast()), hi4);
                hi4 = f32x4_relaxed_madd(p1, v128_load(vk1.add(16).cast()), hi4);
                hi3 = f32x4_relaxed_madd(p0, v128_load(vk0.add(12).cast()), hi3);
                hi3 = f32x4_relaxed_madd(p1, v128_load(vk1.add(12).cast()), hi3);
                hi2 = f32x4_relaxed_madd(p0, v128_load(vk0.add(8).cast()), hi2);
                hi2 = f32x4_relaxed_madd(p1, v128_load(vk1.add(8).cast()), hi2);
                hi1 = f32x4_relaxed_madd(p0, v128_load(vk0.add(4).cast()), hi1);
                hi1 = f32x4_relaxed_madd(p1, v128_load(vk1.add(4).cast()), hi1);
                hi0 = f32x4_relaxed_madd(p0, v128_load(vk0.cast()), hi0);
                hi0 = f32x4_relaxed_madd(p1, v128_load(vk1.cast()), hi0);
                i += 2;
            }
            if i < k1 {
                let p0 = f32x4_splat(*ep.add(i));
                let vk0 = v_hi.byte_add(*vo.add(i) as usize);
                hi7 = f32x4_relaxed_madd(p0, v128_load(vk0.add(28).cast()), hi7);
                hi6 = f32x4_relaxed_madd(p0, v128_load(vk0.add(24).cast()), hi6);
                hi5 = f32x4_relaxed_madd(p0, v128_load(vk0.add(20).cast()), hi5);
                hi4 = f32x4_relaxed_madd(p0, v128_load(vk0.add(16).cast()), hi4);
                hi3 = f32x4_relaxed_madd(p0, v128_load(vk0.add(12).cast()), hi3);
                hi2 = f32x4_relaxed_madd(p0, v128_load(vk0.add(8).cast()), hi2);
                hi1 = f32x4_relaxed_madd(p0, v128_load(vk0.add(4).cast()), hi1);
                hi0 = f32x4_relaxed_madd(p0, v128_load(vk0.cast()), hi0);
            }
            k0 = k1;
        }
        let inv_v = f32x4_splat(inv);
        v128_store(dst.add(0).cast(), f32x4_mul(lo0, inv_v));
        v128_store(dst.add(4).cast(), f32x4_mul(lo1, inv_v));
        v128_store(dst.add(8).cast(), f32x4_mul(lo2, inv_v));
        v128_store(dst.add(12).cast(), f32x4_mul(lo3, inv_v));
        v128_store(dst.add(16).cast(), f32x4_mul(lo4, inv_v));
        v128_store(dst.add(20).cast(), f32x4_mul(lo5, inv_v));
        v128_store(dst.add(24).cast(), f32x4_mul(lo6, inv_v));
        v128_store(dst.add(28).cast(), f32x4_mul(lo7, inv_v));
        v128_store(dst.add(32).cast(), f32x4_mul(hi0, inv_v));
        v128_store(dst.add(36).cast(), f32x4_mul(hi1, inv_v));
        v128_store(dst.add(40).cast(), f32x4_mul(hi2, inv_v));
        v128_store(dst.add(44).cast(), f32x4_mul(hi3, inv_v));
        v128_store(dst.add(48).cast(), f32x4_mul(hi4, inv_v));
        v128_store(dst.add(52).cast(), f32x4_mul(hi5, inv_v));
        v128_store(dst.add(56).cast(), f32x4_mul(hi6, inv_v));
        v128_store(dst.add(60).cast(), f32x4_mul(hi7, inv_v));
    }
}

/// Multi-head in-place SDPA over `nq` head-major queries (`q_inout` [HEADS, nq, HEAD_DIM]) attending to
/// `n_active` compacted head-major keys/values (`k_heads, v_heads` [HEADS, n_active, HEAD_DIM]), scale = 1.0.
#[cfg(feature = "c3-mini")]
#[inline(never)]
fn sdpa_heads_all_hm_inplace<const NH: usize>(
    q_inout: &mut [f32],
    k_heads: &[f32],
    v_heads: &[f32],
    nq: usize,
    n_active: usize,
    scores: &mut [f32],
) {
    assert!(n_active <= MAX_TOKENS && scores.len() >= 4 * MAX_TOKENS);
    if n_active == 0 {
        q_inout[..NH * nq * HEAD_DIM].fill(0.0);
        return;
    }
    let kv_head_stride = n_active * HEAD_DIM;
    let q_head_stride = nq * HEAD_DIM;
    let sp = scores.as_mut_ptr();
    for h in 0..NH {
        let k_base = k_heads[h * kv_head_stride..].as_ptr();
        let v_base = v_heads[h * kv_head_stride..].as_ptr();
        let q_head_ptr = q_inout[h * q_head_stride..].as_mut_ptr();
        let mut qi = 0;
        while qi + 4 <= nq {
            // SAFETY: Slice lengths of `q_hm`, `k_hm`, `v_hm`, and `scores` cover `NH * n_active * HEAD_DIM` and `MAX_TOKENS`.
            unsafe {
                let q0 = q_head_ptr.add(qi * HEAD_DIM);
                let q1 = q0.add(HEAD_DIM);
                let q2 = q0.add(2 * HEAD_DIM);
                let q3 = q0.add(3 * HEAD_DIM);
                let mut m_vec = f32x4_splat(f32::NEG_INFINITY);
                for k in 0..n_active {
                    let r0 = dot4_head64_v(q0, q1, q2, q3, k_base.add(k * HEAD_DIM));
                    *sp.add(k) = f32x4_extract_lane::<0>(r0);
                    *sp.add(MAX_TOKENS + k) = f32x4_extract_lane::<1>(r0);
                    *sp.add(2 * MAX_TOKENS + k) = f32x4_extract_lane::<2>(r0);
                    *sp.add(3 * MAX_TOKENS + k) = f32x4_extract_lane::<3>(r0);
                    m_vec = f32x4_pmax(m_vec, r0);
                }
                let m0 = f32x4_extract_lane::<0>(m_vec);
                let m1 = f32x4_extract_lane::<1>(m_vec);
                let m2 = f32x4_extract_lane::<2>(m_vec);
                let m3 = f32x4_extract_lane::<3>(m_vec);
                let (s01, s23) = scores.split_at_mut(2 * MAX_TOKENS);
                let (s0, s1) = s01.split_at_mut(MAX_TOKENS);
                let (s2, s3) = s23.split_at_mut(MAX_TOKENS);
                softmax_and_accum_v_2q(
                    &mut s0[..MAX_TOKENS],
                    m0,
                    &mut s1[..MAX_TOKENS],
                    m1,
                    n_active,
                    v_base,
                    q_head_ptr.add(qi * HEAD_DIM),
                    q_head_ptr.add((qi + 1) * HEAD_DIM),
                );
                softmax_and_accum_v_2q(
                    &mut s2[..MAX_TOKENS],
                    m2,
                    &mut s3[..MAX_TOKENS],
                    m3,
                    n_active,
                    v_base,
                    q_head_ptr.add((qi + 2) * HEAD_DIM),
                    q_head_ptr.add((qi + 3) * HEAD_DIM),
                );
            }
            qi += 4;
        }
        while qi < nq {
            // SAFETY: Slice lengths of `q_hm`, `k_hm`, `v_hm`, and `scores` cover `NH * n_active * HEAD_DIM` and `MAX_TOKENS`.
            unsafe {
                let qp = q_head_ptr.add(qi * HEAD_DIM);
                let mut max_s = f32::NEG_INFINITY;
                for k in 0..n_active {
                    let sc = dot_simd::<HEAD_DIM>(qp, k_base.add(k * HEAD_DIM));
                    *sp.add(k) = sc;
                    if sc > max_s { max_s = sc; }
                }
                softmax_and_accum_v(&mut scores[0..MAX_TOKENS], max_s, n_active, v_base, qp);
            }
            qi += 1;
        }
    }
}

/// Multi-head in-place SDPA over `nq` token-major queries (`q_inout` [nq, D]) attending to `n_active`
/// compacted head-major keys/values (`k_heads, v_heads` [HEADS, n_active, HEAD_DIM]), scale = 1.0.
#[inline(never)]
fn sdpa_heads_hm_inplace(
    q_inout: &mut [f32],
    k_heads: &[f32],
    v_heads: &[f32],
    nq: usize,
    n_active: usize,
    scores: &mut [f32],
) {
    if n_active == 0 {
        q_inout[..nq * D].fill(0.0);
        return;
    }
    let head_stride = n_active * HEAD_DIM;
    for h in 0..HEADS {
        let k_base = k_heads[h * head_stride..].as_ptr();
        let v_base = v_heads[h * head_stride..].as_ptr();
        let h_off = h * HEAD_DIM;
        let mut qi = 0;
        while qi + 4 <= nq {
            let q0 = q_inout[qi * D + h_off..].as_ptr();
            let q1 = q_inout[(qi + 1) * D + h_off..].as_ptr();
            let q2 = q_inout[(qi + 2) * D + h_off..].as_ptr();
            let q3 = q_inout[(qi + 3) * D + h_off..].as_ptr();
            let mut m0 = f32::NEG_INFINITY;
            let mut m1 = f32::NEG_INFINITY;
            let mut m2 = f32::NEG_INFINITY;
            let mut m3 = f32::NEG_INFINITY;
            for k in 0..n_active {
                // SAFETY: Slice lengths of `q_hm`, `k_hm`, `v_hm`, and `scores` cover `n_heads * n_active * HEAD_DIM` and `MAX_TOKENS`.
                let (s0, s1, s2, s3) = unsafe { dot4_head64(q0, q1, q2, q3, k_base.add(k * HEAD_DIM)) };
                scores[k] = s0;
                scores[MAX_TOKENS + k] = s1;
                scores[2 * MAX_TOKENS + k] = s2;
                scores[3 * MAX_TOKENS + k] = s3;
                if s0 > m0 { m0 = s0; }
                if s1 > m1 { m1 = s1; }
                if s2 > m2 { m2 = s2; }
                if s3 > m3 { m3 = s3; }
            }
            softmax_and_accum_v(&mut scores[0..MAX_TOKENS], m0, n_active, v_base, q_inout[qi * D + h_off..].as_mut_ptr());
            softmax_and_accum_v(&mut scores[MAX_TOKENS..2 * MAX_TOKENS], m1, n_active, v_base, q_inout[(qi + 1) * D + h_off..].as_mut_ptr());
            softmax_and_accum_v(&mut scores[2 * MAX_TOKENS..3 * MAX_TOKENS], m2, n_active, v_base, q_inout[(qi + 2) * D + h_off..].as_mut_ptr());
            softmax_and_accum_v(&mut scores[3 * MAX_TOKENS..4 * MAX_TOKENS], m3, n_active, v_base, q_inout[(qi + 3) * D + h_off..].as_mut_ptr());
            qi += 4;
        }
        while qi < nq {
            let qp = q_inout[qi * D + h_off..].as_ptr();
            let mut max_s = f32::NEG_INFINITY;
            for k in 0..n_active {
                // SAFETY: Slice lengths of `q_hm`, `k_hm`, `v_hm`, and `scores` cover `n_heads * n_active * HEAD_DIM` and `MAX_TOKENS`.
                let sc = dot_simd::<HEAD_DIM>(qp, unsafe { k_base.add(k * HEAD_DIM) });
                scores[k] = sc;
                if sc > max_s { max_s = sc; }
            }
            softmax_and_accum_v(&mut scores[0..MAX_TOKENS], max_s, n_active, v_base, q_inout[qi * D + h_off..].as_mut_ptr());
            qi += 1;
        }
    }
}

// --- FrameToken 11 features (exact match to text_layers.py) ---

#[inline(always)]
fn slice_min(s: &[f32]) -> f32 {
    let mut m = s[0];
    for &v in &s[1..] {
        if v < m {
            m = v;
        }
    }
    m
}

fn select_nth_f32(arr: &mut [f32], k: usize) {
    let mut lo = 0usize;
    let mut hi = arr.len() - 1;
    while hi - lo >= 16 {
        let mid = lo + ((hi - lo) >> 1);
        if arr[mid] < arr[lo] { arr.swap(lo, mid); }
        if arr[hi] < arr[lo] { arr.swap(lo, hi); }
        if arr[hi] < arr[mid] { arr.swap(mid, hi); }
        let pivot = arr[mid];
        let mut i = lo;
        let mut j = hi;
        loop {
            while arr[i] < pivot { i += 1; }
            while arr[j] > pivot { j -= 1; }
            if i >= j {
                break;
            }
            arr.swap(i, j);
            i += 1;
            j -= 1;
        }
        if k <= j {
            hi = j;
        } else {
            lo = j + 1;
        }
    }
    for i in (lo + 1)..=hi {
        let x = arr[i];
        let mut j = i;
        while j > lo && arr[j - 1] > x {
            arr[j] = arr[j - 1];
            j -= 1;
        }
        arr[j] = x;
    }
}

#[inline(never)]
fn compute_frame_features(ctx: &[f32], loc: f32, raw_scale: f32, out: &mut [f32; FRAME_IN], sort_buf: &mut [f32]) {
    let degenerate = if raw_scale < 1e-3 { 1.0f32 } else { 0.0 };
    let scale = raw_scale.max(1e-3);
    out[0] = (loc / scale).asinh();
    out[1] = if loc == 0.0 { 0.0 } else { loc.signum() * loc.abs().ln_1p() };
    out[2] = scale.ln();
    out[3] = degenerate;

    let l = ctx.len();
    let first = ctx.iter().position(|x| x.is_finite()).unwrap_or(l);
    let n = (l - first) as f64;
    let denom = scale.max(1e-12);
    let fracs = [1.0f64, 0.5, 0.25, 0.125];
    let mut fi = 4;
    for &f in &fracs {
        let k = (n * f).floor() as usize;
        let start = l.saturating_sub(k);
        let mut cnt = 0usize;
        let mut sum = 0.0f64;
        for &v in &ctx[start..l] {
            if v.is_finite() {
                sort_buf[cnt] = v;
                sum += v as f64;
                cnt += 1;
            }
        }
        let (std_val, iqr_val) = if cnt >= 2 {
            let mean = sum / (cnt as f64);
            let mut vsum = 0.0f64;
            for &v in &sort_buf[..cnt] {
                let d = (v as f64) - mean;
                vsum += d * d;
            }
            let std = (vsum / (cnt as f64)).sqrt() as f32;
            let last = (cnt - 1) as f32;
            let pos75 = 0.75f32 * last;
            let lo75 = pos75.floor() as usize;
            let hi75 = (lo75 + 1).min(cnt - 1);
            select_nth_f32(&mut sort_buf[..cnt], lo75);
            let v_lo75 = sort_buf[lo75];
            let q75 = if hi75 > lo75 && pos75 != (lo75 as f32) {
                let v_hi75 = slice_min(&sort_buf[lo75 + 1..cnt]);
                v_lo75 + (v_hi75 - v_lo75) * (pos75 - lo75 as f32)
            } else {
                v_lo75
            };
            let q25 = if cnt == 2 {
                let v_hi25 = slice_min(&sort_buf[1..2]);
                v_lo75 + (v_hi25 - v_lo75) * 0.25f32
            } else {
                let pos25 = 0.25f32 * last;
                let lo25 = pos25.floor() as usize;
                let hi25 = lo25 + 1;
                select_nth_f32(&mut sort_buf[..lo75], lo25);
                let v_lo25 = sort_buf[lo25];
                if pos25 == (lo25 as f32) {
                    v_lo25
                } else {
                    let v_hi25 = if hi25 == lo75 { v_lo75 } else { slice_min(&sort_buf[lo25 + 1..lo75]) };
                    v_lo25 + (v_hi25 - v_lo25) * (pos25 - lo25 as f32)
                }
            };
            (std, q75 - q25)
        } else {
            (0.0f32, 0.0f32)
        };
        if f < 1.0 {
            out[fi] = (std_val / denom).max(1e-3).ln();
            fi += 1;
        }
        out[fi] = (iqr_val / denom).max(1e-3).ln();
        fi += 1;
    }
}

// --- Core Execution Scratch Arena ---

struct Scratch {
    state: Vec<f32>, // [MAX_ROW_TOKENS * D]
    k: Vec<f32>,     // [MAX_TOKENS * D]
    v: Vec<f32>,     // [MAX_TOKENS * D]
    q_buf: Vec<f32>, // [MAX_TOKENS * D] when SINGLE_PASS_QKV else [TILE * D]
    norm: Vec<f32>,  // [TILE * D]
    tmp: Vec<f32>,        // [TILE * D]
    ff_hid: Vec<f32>,     // [TILE * FF]
    out_raw: Vec<f32>,    // [MAX_OUT_PATCHES * OUT_WIDTH]
    scores: Vec<f32>,
    phase_cos: Vec<f32>,
    phase_sin: Vec<f32>,
    qt: QuantTile,
    speeds: [f32; HEAD_DIM / 2],
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    sort_buf: Vec<f32>,
}

impl Scratch {
    fn new() -> Self {
        let speeds = make_pair_speeds();
        let half = HEAD_DIM / 2;
        let n_pos = MAX_TOKENS + 1;
        let mut rope_cos = vec![1.0f32; n_pos * half];
        let mut rope_sin = vec![0.0f32; n_pos * half];
        for idx in 0..n_pos {
            let pos = (idx as i32) - 1;
            let pf = pos as f32;
            let off = idx * half;
            for p in (0..half).step_by(2) {
                let (sn, cs) = (pf * speeds[p]).sin_cos();
                rope_cos[off + p] = cs;
                rope_sin[off + p] = sn;
            }
        }
        Self {
            state: vec![0.0; BATCH_MULT * MAX_ROW_TOKENS * D],
            k: vec![0.0; BATCH_MULT * MAX_TOKENS * D],
            v: vec![0.0; BATCH_MULT * MAX_TOKENS * D],
            q_buf: vec![0.0; if SINGLE_PASS_QKV { BATCH_MULT * MAX_TOKENS } else { TILE } * D],
            norm: vec![0.0; TILE * D],
            tmp: vec![0.0; TILE * D],
            ff_hid: vec![0.0; TILE * FF],
            out_raw: if HAS_BACK { vec![0.0; BATCH_MULT * MAX_OUT_PATCHES * OUT_WIDTH] } else { Vec::new() },
            scores: vec![0.0; 4 * MAX_TOKENS],
            phase_cos: vec![1.0; BATCH_MULT * MAX_ROWS * HEADS * (HEAD_DIM / 2)],
            phase_sin: vec![0.0; BATCH_MULT * MAX_ROWS * HEADS * (HEAD_DIM / 2)],
            qt: QuantTile::new(),
            speeds,
            rope_cos,
            rope_sin,
            sort_buf: if HAS_FRONT { vec![0.0; MAX_CONTEXT] } else { Vec::new() },
        }
    }
}

struct RunMeta {
    n_rows: usize,
    n_targets: usize,
    total_tokens: usize,
    num_ctx_patches: usize,
    num_out_patches: usize,
    num_text_tokens: usize,
    horizon: usize,
    has_agg: bool,
    loc: [f32; MAX_ROWS],
    scale: [f32; MAX_ROWS],
    skip: [u8; MAX_ROWS],
    attn_mask: Vec<u8>,
    ctx_mask: Vec<u8>,
    pos_ids: Vec<i32>,
    fut_cov_mask: Vec<u8>,
    agg_mask: Vec<u8>,
}

impl RunMeta {
    fn new() -> Self {
        Self {
            n_rows: 0,
            n_targets: 0,
            total_tokens: 0,
            num_ctx_patches: 0,
            num_out_patches: 0,
            num_text_tokens: 0,
            horizon: 0,
            has_agg: false,
            loc: [0.0; MAX_ROWS],
            scale: [1.0; MAX_ROWS],
            skip: [0; MAX_ROWS],
            attn_mask: vec![0; MAX_ROW_TOKENS],
            ctx_mask: vec![0; MAX_ROWS * (MAX_CONTEXT / PATCH)],
            pos_ids: vec![0; MAX_TOKENS],
            fut_cov_mask: vec![0; MAX_TARGETS * MAX_HORIZON],
            agg_mask: vec![0; MAX_HORIZON],
        }
    }
}

// --- Encoder Layer Execution ---

#[inline(never)]
fn run_encoder_layers(
    w: &[u8],
    meta: &RunMeta,
    s: &mut Scratch,
    #[cfg(feature = "c3-mini")] group_ov_vals: &[i16],
    #[cfg(feature = "c3-mini")] group_ov_scales: &[f32],
    #[cfg(feature = "c3-mini")] q8_sum_w: &[i16],
) -> usize {
    let n_rows = meta.n_rows;
    let total_tokens = meta.total_tokens;
    let f = meta.num_out_patches;
    let mut cur_tokens = total_tokens;

    #[allow(clippy::reversed_empty_ranges)]
    for li in 0..NUM_LAYERS {
        let loff = OFF_LAYERS + li * LAYER_STRIDE;
        let is_very_last = IS_LAST_SHARD && (li + 1 == NUM_LAYERS);
        let n_out = if is_very_last { f } else { cur_tokens };
        let q_start = cur_tokens - n_out;

        // If very last layer AND multi-row, compute SeriesPhase angles from pre-TimeSelfAttention state.
        if is_very_last && n_rows > 1 {
            compute_series_phase(
                w,
                loff + L_GRP_PHASE,
                &s.state,
                n_rows,
                total_tokens,
                &meta.ctx_mask,
                meta.num_ctx_patches,
                meta.num_text_tokens,
                &s.speeds,
                &mut s.phase_cos,
                &mut s.phase_sin,
            );
        }

        // 1. TimeSelfAttention (independent per row, tiled over TILE=32 for minimal scratch RAM)
        for r in 0..n_rows {
            let row_off = r * cur_tokens * D;
            let row_mask = &meta.attn_mask[r * total_tokens..(r + 1) * total_tokens];
            let mut n_kept = 0u32;
            for t in 0..(total_tokens - f) {
                if row_mask[t] != 0 {
                    n_kept += 1;
                }
            }
            let logn_base = 1.0 + ((n_kept.max(1) as f32) / LOGN_REF_TIME).ln() / LOGN_REF_TIME.ln();
            let n_active = row_mask[..cur_tokens].iter().filter(|&&m| m != 0).count();
            let head_stride = n_active * HEAD_DIM;

            #[cfg(feature = "c3-mini")]
            {
                let sw_base = SW_LAYERS + li * SW_LAYER_STRIDE;
                // Single-pass QKV: 0..q_start computes K,V only; q_start..cur_tokens reuses s.qt for K,V,Q -> head-major s.q_buf
                let mut logn_gains = [0.0f32; HEADS];
                for h in 0..HEADS {
                    logn_gains[h] = logn_base * read_f32_le(w, loff + L_TIME_LOGN + h * 4);
                }
                let q_head_stride = n_out * HEAD_DIM;
                let half = HEAD_DIM / 2;
                let mut active_idx = 0usize;
                let mut t = 0;
                while t < cur_tokens {
                    let end = if t < q_start { q_start } else { cur_tokens };
                    let chunk = (end - t).min(TILE);
                    rms_norm_prepare_qt::<D>(
                        w,
                        loff + L_TIME_NORM,
                        &s.state[row_off + t * D..row_off + (t + chunk) * D],
                        chunk,
                        &mut s.qt,
                    );
                    let with_q = t >= q_start;
                    let stride_kvq = if with_q { 3 * D } else { 2 * D };
                    q8_blk4_mat::<D>(w, loff + L_TIME_Q, q8_sum_w, sw_base + SW_L_TIME_KVQ, stride_kvq, &s.qt, chunk, &mut s.ff_hid[..chunk * stride_kvq]);
                    let mut kv_idx = active_idx;
                    for local in 0..chunk {
                        let ki = t + local;
                        if row_mask[ki] == 0 {
                            continue;
                        }
                        let base_tok = local * stride_kvq;
                        let k_tok = &s.ff_hid[base_tok..base_tok + D];
                        let v_tok = &s.ff_hid[base_tok + D..base_tok + 2 * D];
                        let pos = meta.pos_ids[ki];
                        let idx = pos + 1;
                        if idx >= 0 && (idx as usize) <= MAX_TOKENS {
                            let off = (idx as usize) * half;
                            let cos_h = &s.rope_cos[off..off + half];
                            let sin_h = &s.rope_sin[off..off + half];
                            for h in 0..HEADS {
                                let dst_off = h * head_stride + kv_idx * HEAD_DIM;
                                rms_norm_rope_head_copy(
                                    w,
                                    loff + L_TIME_KNORM,
                                    &k_tok[h * HEAD_DIM..(h + 1) * HEAD_DIM],
                                    &mut s.k[dst_off..dst_off + HEAD_DIM],
                                    cos_h,
                                    sin_h,
                                    1.0,
                                );
                                s.v[dst_off..dst_off + HEAD_DIM].copy_from_slice(&v_tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                            }
                        } else {
                            for h in 0..HEADS {
                                let dst_off = h * head_stride + kv_idx * HEAD_DIM;
                                let kh = &mut s.k[dst_off..dst_off + HEAD_DIM];
                                kh.copy_from_slice(&k_tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                                rms_norm_inplace_head(w, loff + L_TIME_KNORM, kh, 1.0);
                                apply_time_rope_head_fallback(kh, pos, &s.speeds);
                                s.v[dst_off..dst_off + HEAD_DIM].copy_from_slice(&v_tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                            }
                        }
                        kv_idx += 1;
                    }
                    if with_q {
                        for qi in 0..chunk {
                            let q_tok = t - q_start + qi;
                            let pos = meta.pos_ids[t + qi];
                            let idx = pos + 1;
                            let q_src_base = qi * 3 * D + 2 * D;
                            let tok = &s.ff_hid[q_src_base..q_src_base + D];
                            if idx >= 0 && (idx as usize) <= MAX_TOKENS {
                                let off = (idx as usize) * half;
                                let cos_h = &s.rope_cos[off..off + half];
                                let sin_h = &s.rope_sin[off..off + half];
                                for h in 0..HEADS {
                                    let dst_off = h * q_head_stride + q_tok * HEAD_DIM;
                                    rms_norm_rope_head_copy(
                                        w,
                                        loff + L_TIME_QNORM,
                                        &tok[h * HEAD_DIM..(h + 1) * HEAD_DIM],
                                        &mut s.q_buf[dst_off..dst_off + HEAD_DIM],
                                        cos_h,
                                        sin_h,
                                        logn_gains[h],
                                    );
                                }
                            } else {
                                for h in 0..HEADS {
                                    let dst_off = h * q_head_stride + q_tok * HEAD_DIM;
                                    let sh = &mut s.q_buf[dst_off..dst_off + HEAD_DIM];
                                    sh.copy_from_slice(&tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                                    rms_norm_inplace_head(w, loff + L_TIME_QNORM, sh, logn_gains[h]);
                                    apply_time_rope_head_fallback(sh, pos, &s.speeds);
                                }
                            }
                        }
                    }
                    active_idx = kv_idx;
                    t += chunk;
                }

                sdpa_heads_all_hm_inplace::<HEADS>(&mut s.q_buf[..n_out * D], &s.k, &s.v, n_out, n_active, &mut s.scores);

                let mut qi_base = 0;
                while qi_base < n_out {
                    let ch = (n_out - qi_base).min(TILE);
                    let src_tok = q_start + qi_base;
                    s.qt.prepare_hm(n_out, &s.q_buf[..n_out * D], qi_base, ch);
                    q8_blk4_mat::<D>(w, loff + L_TIME_O, q8_sum_w, sw_base + SW_L_TIME_O, D, &s.qt, ch, &mut s.tmp[..ch * D]);
                    if is_very_last {
                        let src_base = row_off + src_tok * D;
                        let dst_base = r * n_out * D + qi_base * D;
                        for i in 0..ch * D {
                            s.state[dst_base + i] = s.state[src_base + i] + s.tmp[i];
                        }
                    } else {
                        add_slice(
                            &mut s.state[row_off + src_tok * D..row_off + (src_tok + ch) * D],
                            &s.tmp[..ch * D],
                        );
                    }
                    qi_base += ch;
                }
            }
            #[cfg(not(feature = "c3-mini"))]
            {
                // Two-pass QKV (c3-small-front / c3-small-back) to stay strictly < 96 MB
                let mut active_idx = 0usize;
                let mut t = 0;
                while t < cur_tokens {
                    let chunk = (cur_tokens - t).min(TILE);
                    rms_norm_rows::<D>(
                        w,
                        loff + L_TIME_NORM,
                        &s.state[row_off + t * D..row_off + (t + chunk) * D],
                        chunk,
                        &mut s.norm[..chunk * D],
                    );
                    s.qt.prepare(D, &s.norm[..chunk * D], chunk);
                    q8_mat_prepared::<D>(w, loff + L_TIME_K, D, &s.qt, chunk, &mut s.tmp[..chunk * D]);
                    let mut k_idx = active_idx;
                    for local in 0..chunk {
                        let ki = t + local;
                        if row_mask[ki] == 0 {
                            continue;
                        }
                        let tok = &mut s.tmp[local * D..(local + 1) * D];
                        for h in 0..HEADS {
                            rms_norm_inplace_head(w, loff + L_TIME_KNORM, &mut tok[h * HEAD_DIM..(h + 1) * HEAD_DIM], 1.0);
                        }
                        apply_time_rope_token(tok, meta.pos_ids[ki], &s.rope_cos, &s.rope_sin, &s.speeds);
                        for h in 0..HEADS {
                            let dst_off = h * head_stride + k_idx * HEAD_DIM;
                            s.k[dst_off..dst_off + HEAD_DIM].copy_from_slice(&tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                        }
                        k_idx += 1;
                    }
                    q8_mat_prepared::<D>(w, loff + L_TIME_V, D, &s.qt, chunk, &mut s.tmp[..chunk * D]);
                    let mut v_idx = active_idx;
                    for local in 0..chunk {
                        let ki = t + local;
                        if row_mask[ki] == 0 {
                            continue;
                        }
                        let tok = &s.tmp[local * D..(local + 1) * D];
                        for h in 0..HEADS {
                            let dst_off = h * head_stride + v_idx * HEAD_DIM;
                            s.v[dst_off..dst_off + HEAD_DIM].copy_from_slice(&tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                        }
                        v_idx += 1;
                    }
                    active_idx = k_idx;
                    t += chunk;
                }

                let mut qi_base = 0;
                while qi_base < n_out {
                    let ch = (n_out - qi_base).min(TILE);
                    let src_tok = q_start + qi_base;
                    rms_norm_rows::<D>(
                        w,
                        loff + L_TIME_NORM,
                        &s.state[row_off + src_tok * D..row_off + (src_tok + ch) * D],
                        ch,
                        &mut s.norm[..ch * D],
                    );
                    s.qt.prepare(D, &s.norm[..ch * D], ch);
                    q8_mat_prepared::<D>(w, loff + L_TIME_Q, D, &s.qt, ch, &mut s.q_buf[..ch * D]);
                    for qi in 0..ch {
                        let tok = &mut s.q_buf[qi * D..(qi + 1) * D];
                        for h in 0..HEADS {
                            let gain = read_f32_le(w, loff + L_TIME_LOGN + h * 4);
                            rms_norm_inplace_head(w, loff + L_TIME_QNORM, &mut tok[h * HEAD_DIM..(h + 1) * HEAD_DIM], logn_base * gain);
                        }
                        apply_time_rope_token(tok, meta.pos_ids[src_tok + qi], &s.rope_cos, &s.rope_sin, &s.speeds);
                    }
                    sdpa_heads_hm_inplace(&mut s.q_buf[..ch * D], &s.k, &s.v, ch, n_active, &mut s.scores);
                    s.qt.prepare(D, &s.q_buf[..ch * D], ch);
                    q8_mat_prepared::<D>(w, loff + L_TIME_O, D, &s.qt, ch, &mut s.tmp[..ch * D]);
                    if is_very_last {
                        let src_base = row_off + src_tok * D;
                        let dst_base = r * n_out * D + qi_base * D;
                        for i in 0..ch * D {
                            s.state[dst_base + i] = s.state[src_base + i] + s.tmp[i];
                        }
                    } else {
                        add_slice(
                            &mut s.state[row_off + src_tok * D..row_off + (src_tok + ch) * D],
                            &s.tmp[..ch * D],
                        );
                    }
                    qi_base += ch;
                }
            }
        }
        cur_tokens = n_out;

        // 2. GroupSelfAttention
        if n_rows == 1 {
            // Exact univariate shortcut (layers.py:428): state += (O @ V)(norm(state)) in TILE chunks
            #[cfg(feature = "c3-mini")]
            {
                let ng = D / 64;
                let ov_vals = &group_ov_vals[li * D * D..(li + 1) * D * D];
                let ov_scales = &group_ov_scales[li * D * ng..(li + 1) * D * ng];
                let mut t = 0;
                while t < cur_tokens {
                    let ch = (cur_tokens - t).min(TILE);
                    rms_norm_prepare_qt_i16::<D>(w, loff + L_GRP_NORM, &s.state[t * D..(t + ch) * D], ch, &mut s.qt);
                    q12_blk4_mat_add_prepared::<D, D>(ov_scales, ov_vals, &s.qt, ch, &mut s.state[t * D..(t + ch) * D]);
                    t += ch;
                }
            }
            #[cfg(not(feature = "c3-mini"))]
            {
                let mut t = 0;
                while t < cur_tokens {
                    let ch = (cur_tokens - t).min(TILE);
                    rms_norm_rows::<D>(w, loff + L_GRP_NORM, &s.state[t * D..(t + ch) * D], ch, &mut s.norm[..ch * D]);
                    s.qt.prepare(D, &s.norm[..ch * D], ch);
                    q8_mat_prepared::<D>(w, loff + L_GRP_V, D, &s.qt, ch, &mut s.tmp[..ch * D]);
                    s.qt.prepare(D, &s.tmp[..ch * D], ch);
                    q8_mat_prepared::<D>(w, loff + L_GRP_O, D, &s.qt, ch, &mut s.norm[..ch * D]);
                    add_slice(&mut s.state[t * D..(t + ch) * D], &s.norm[..ch * D]);
                    t += ch;
                }
            }
        } else {
            // Full multi-row GroupSelfAttention with SeriesPhase!
            if !is_very_last {
                compute_series_phase(
                    w,
                    loff + L_GRP_PHASE,
                    &s.state,
                    n_rows,
                    total_tokens,
                    &meta.ctx_mask,
                    meta.num_ctx_patches,
                    meta.num_text_tokens,
                    &s.speeds,
                    &mut s.phase_cos,
                    &mut s.phase_sin,
                );
            }
            let unturned = if is_very_last { 0 } else { meta.num_text_tokens };
            let mask_offset = if is_very_last { total_tokens - f } else { 0 };
            let half = HEAD_DIM / 2;

            // Batch up to TILE / n_rows active time positions into a single Q/K/V/O tile (0 extra RAM)
            let b_pos_max = TILE / n_rows;
            let k_hm_off = TILE * D;
            let v_hm_off = TILE * D;
            let mut pos_idx = [0usize; TILE];
            let mut pos_kept = [0usize; TILE];
            let mut g_mask = [0u8; TILE * MAX_ROWS];
            let mut t = 0;
            while t < cur_tokens {
                let mut b_pos = 0usize;
                while t < cur_tokens && b_pos < b_pos_max {
                    let mut n_kept = 0usize;
                    for r in 0..n_rows {
                        let m = meta.attn_mask[r * total_tokens + mask_offset + t];
                        g_mask[b_pos * n_rows + r] = m;
                        if m != 0 {
                            n_kept += 1;
                        }
                    }
                    if n_kept > 0 {
                        pos_idx[b_pos] = t;
                        pos_kept[b_pos] = n_kept;
                        b_pos += 1;
                    }
                    t += 1;
                }
                if b_pos == 0 {
                    break;
                }
                let ntok = b_pos * n_rows;
                for p in 0..b_pos {
                    let pt = pos_idx[p];
                    for r in 0..n_rows {
                        let dst = (p * n_rows + r) * D;
                        let src = (r * cur_tokens + pt) * D;
                        s.tmp[dst..dst + D].copy_from_slice(&s.state[src..src + D]);
                    }
                }
                #[cfg(feature = "c3-mini")]
                {
                    let sw_base = SW_LAYERS + li * SW_LAYER_STRIDE;
                    rms_norm_prepare_qt::<D>(w, loff + L_GRP_NORM, &s.tmp[..ntok * D], ntok, &mut s.qt);
                    q8_blk4_mat::<D>(w, loff + L_GRP_Q, q8_sum_w, sw_base + SW_L_GRP_KVQ, 3 * D, &s.qt, ntok, &mut s.ff_hid[..ntok * 3 * D]);
                    for tok_i in 0..ntok {
                        let src = tok_i * 3 * D;
                        let dst = tok_i * D;
                        s.k[dst..dst + D].copy_from_slice(&s.ff_hid[src..src + D]);
                        s.v[dst..dst + D].copy_from_slice(&s.ff_hid[src + D..src + 2 * D]);
                        s.q_buf[dst..dst + D].copy_from_slice(&s.ff_hid[src + 2 * D..src + 3 * D]);
                    }
                }
                #[cfg(not(feature = "c3-mini"))]
                {
                    rms_norm_rows::<D>(w, loff + L_GRP_NORM, &s.tmp[..ntok * D], ntok, &mut s.norm[..ntok * D]);
                    s.qt.prepare(D, &s.norm[..ntok * D], ntok);
                    q8_mat_prepared::<D>(w, loff + L_GRP_Q, D, &s.qt, ntok, &mut s.q_buf[..ntok * D]);
                    q8_mat_prepared::<D>(w, loff + L_GRP_K, D, &s.qt, ntok, &mut s.k[..ntok * D]);
                    q8_mat_prepared::<D>(w, loff + L_GRP_V, D, &s.qt, ntok, &mut s.v[..ntok * D]);
                }

                for p in 0..b_pos {
                    let n_active = pos_kept[p];
                    let base_tok = p * n_rows;
                    if n_active == 1 {
                        let mut active_r = 0usize;
                        for r in 0..n_rows {
                            if g_mask[base_tok + r] != 0 {
                                active_r = r;
                                break;
                            }
                        }
                        let v_src = (base_tok + active_r) * D;
                        for r in 0..n_rows {
                            let q_dst = (base_tok + r) * D;
                            s.q_buf[q_dst..q_dst + D].copy_from_slice(&s.v[v_src..v_src + D]);
                        }
                        continue;
                    }
                    let head_stride = n_active * HEAD_DIM;
                    let g_logn = 1.0 + ((n_active as f32) / LOGN_REF_GROUP).ln() / LOGN_REF_GROUP.ln();
                    let turn_now = pos_idx[p] >= unturned;

                    for r in 0..n_rows {
                        for h in 0..HEADS {
                            let gain = read_f32_le(w, loff + L_GRP_LOGN + h * 4);
                            let qh = &mut s.q_buf[(base_tok + r) * D + h * HEAD_DIM..(base_tok + r) * D + (h + 1) * HEAD_DIM];
                            rms_norm_inplace_head(w, loff + L_GRP_QNORM, qh, g_logn * gain);
                            if turn_now {
                                let pb = (r * HEADS + h) * half;
                                apply_series_phase_head(qh, &s.phase_cos[pb..pb + half], &s.phase_sin[pb..pb + half]);
                            }
                        }
                    }

                    let (k_batch, k_hm) = s.k.split_at_mut(k_hm_off);
                    let (v_batch, v_hm) = s.v.split_at_mut(v_hm_off);
                    let mut k_idx = 0usize;
                    for r in 0..n_rows {
                        if g_mask[base_tok + r] == 0 {
                            continue;
                        }
                        let k_tok = &mut k_batch[(base_tok + r) * D..(base_tok + r + 1) * D];
                        let v_tok = &v_batch[(base_tok + r) * D..(base_tok + r + 1) * D];
                        for h in 0..HEADS {
                            let kh = &mut k_tok[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                            rms_norm_inplace_head(w, loff + L_GRP_KNORM, kh, 1.0);
                            if turn_now {
                                let pb = (r * HEADS + h) * half;
                                apply_series_phase_head(kh, &s.phase_cos[pb..pb + half], &s.phase_sin[pb..pb + half]);
                            }
                            let dst_off = h * head_stride + k_idx * HEAD_DIM;
                            k_hm[dst_off..dst_off + HEAD_DIM].copy_from_slice(kh);
                            v_hm[dst_off..dst_off + HEAD_DIM].copy_from_slice(&v_tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                        }
                        k_idx += 1;
                    }

                    sdpa_heads_hm_inplace(
                        &mut s.q_buf[base_tok * D..(base_tok + n_rows) * D],
                        k_hm,
                        v_hm,
                        n_rows,
                        n_active,
                        &mut s.scores,
                    );
                }

                #[cfg(feature = "c3-mini")]
                {
                    let sw_base = SW_LAYERS + li * SW_LAYER_STRIDE;
                    s.qt.prepare_u7(D, &s.q_buf[..ntok * D], ntok);
                    q8_blk4_mat::<D>(w, loff + L_GRP_O, q8_sum_w, sw_base + SW_L_GRP_O, D, &s.qt, ntok, &mut s.tmp[..ntok * D]);
                }
                #[cfg(not(feature = "c3-mini"))]
                {
                    s.qt.prepare(D, &s.q_buf[..ntok * D], ntok);
                    q8_mat_prepared::<D>(w, loff + L_GRP_O, D, &s.qt, ntok, &mut s.tmp[..ntok * D]);
                }
                for p in 0..b_pos {
                    let pt = pos_idx[p];
                    for r in 0..n_rows {
                        let src = (p * n_rows + r) * D;
                        add_slice(
                            &mut s.state[(r * cur_tokens + pt) * D..(r * cur_tokens + pt + 1) * D],
                            &s.tmp[src..src + D],
                        );
                    }
                }
            }
        }

        // 3. FeedForward (tiled over TILE tokens across all n_rows * cur_tokens)
        let total_tok = n_rows * cur_tokens;
        let mut t = 0;
        while t < total_tok {
            let chunk = (total_tok - t).min(TILE);
            #[cfg(feature = "c3-mini")]
            {
                let sw_base = SW_LAYERS + li * SW_LAYER_STRIDE;
                rms_norm_prepare_qt::<D>(w, loff + L_FF_NORM, &s.state[t * D..(t + chunk) * D], chunk, &mut s.qt);
                q8_blk4_mat::<D>(w, loff + L_FF_WI, q8_sum_w, sw_base + SW_L_FF_WI, FF, &s.qt, chunk, &mut s.ff_hid[..chunk * FF]);
                silu_prepare_qt::<FF>(&mut s.ff_hid[..chunk * FF], chunk, &mut s.qt);
                q8_blk4_mat::<FF>(w, loff + L_FF_WO, q8_sum_w, sw_base + SW_L_FF_WO, D, &s.qt, chunk, &mut s.tmp[..chunk * D]);
            }
            #[cfg(not(feature = "c3-mini"))]
            {
                rms_norm_rows::<D>(w, loff + L_FF_NORM, &s.state[t * D..(t + chunk) * D], chunk, &mut s.norm[..chunk * D]);
                s.qt.prepare(D, &s.norm[..chunk * D], chunk);
                q8_mat_prepared::<D>(w, loff + L_FF_WI, FF, &s.qt, chunk, &mut s.ff_hid[..chunk * FF]);
                silu_inplace(&mut s.ff_hid[..chunk * FF]);
                s.qt.prepare(FF, &s.ff_hid[..chunk * FF], chunk);
                q8_mat_prepared::<FF>(w, loff + L_FF_WO, D, &s.qt, chunk, &mut s.tmp[..chunk * D]);
            }
            add_slice(&mut s.state[t * D..(t + chunk) * D], &s.tmp[..chunk * D]);
            t += chunk;
        }
    }
    cur_tokens
}

#[cfg(feature = "c3-mini")]
#[inline(never)]
fn run_encoder_layers_batched(
    w: &[u8],
    meta: &RunMeta,
    s: &mut Scratch,
    group_ov_vals: &[i16],
    group_ov_scales: &[f32],
    q8_sum_w: &[i16],
) -> usize {
    let n_rows = meta.n_rows;
    let total_tokens = meta.total_tokens;
    let f = meta.num_out_patches;
    let mut cur_tokens = total_tokens;
    let half = HEAD_DIM / 2;
    let half_tile = TILE / 2;
    let phase_stride = n_rows * HEADS * half;

    #[allow(clippy::reversed_empty_ranges)]
    for li in 0..NUM_LAYERS {
        let loff = OFF_LAYERS + li * LAYER_STRIDE;
        let sw_base = SW_LAYERS + li * SW_LAYER_STRIDE;
        let is_very_last = IS_LAST_SHARD && (li + 1 == NUM_LAYERS);
        let n_out = if is_very_last { f } else { cur_tokens };
        let q_start = cur_tokens - n_out;

        if is_very_last && n_rows > 1 {
            compute_series_phase(
                w,
                loff + L_GRP_PHASE,
                &s.state[..n_rows * total_tokens * D],
                n_rows,
                total_tokens,
                &meta.ctx_mask,
                meta.num_ctx_patches,
                meta.num_text_tokens,
                &s.speeds,
                &mut s.phase_cos[..phase_stride],
                &mut s.phase_sin[..phase_stride],
            );
            compute_series_phase(
                w,
                loff + L_GRP_PHASE,
                &s.state[n_rows * total_tokens * D..],
                n_rows,
                total_tokens,
                &meta.ctx_mask,
                meta.num_ctx_patches,
                meta.num_text_tokens,
                &s.speeds,
                &mut s.phase_cos[phase_stride..2 * phase_stride],
                &mut s.phase_sin[phase_stride..2 * phase_stride],
            );
        }

        // 1. Batched TimeSelfAttention (pos in heads 0..HEADS, neg in heads HEADS..2*HEADS)
        for r in 0..n_rows {
            let pos_row_off = r * cur_tokens * D;
            let neg_row_off = (n_rows + r) * cur_tokens * D;
            let row_mask = &meta.attn_mask[r * total_tokens..(r + 1) * total_tokens];
            let mut n_kept = 0u32;
            for t in 0..(total_tokens - f) {
                if row_mask[t] != 0 {
                    n_kept += 1;
                }
            }
            let logn_base = 1.0 + ((n_kept.max(1) as f32) / LOGN_REF_TIME).ln() / LOGN_REF_TIME.ln();
            let n_active = row_mask[..cur_tokens].iter().filter(|&&m| m != 0).count();
            let head_stride = n_active * HEAD_DIM;
            let kv_batch_stride = HEADS * head_stride;
            let q_head_stride = n_out * HEAD_DIM;
            let q_batch_stride = HEADS * q_head_stride;

            let mut logn_gains = [0.0f32; HEADS];
            for h in 0..HEADS {
                logn_gains[h] = logn_base * read_f32_le(w, loff + L_TIME_LOGN + h * 4);
            }

            let mut active_idx = 0usize;
            let mut t = 0;
            while t < cur_tokens {
                let end = if t < q_start { q_start } else { cur_tokens };
                let ch = (end - t).min(half_tile);
                rms_norm_prepare_qt_at::<D>(
                    w,
                    loff + L_TIME_NORM,
                    &s.state[pos_row_off + t * D..pos_row_off + (t + ch) * D],
                    ch,
                    0,
                    &mut s.qt,
                );
                rms_norm_prepare_qt_at::<D>(
                    w,
                    loff + L_TIME_NORM,
                    &s.state[neg_row_off + t * D..neg_row_off + (t + ch) * D],
                    ch,
                    ch,
                    &mut s.qt,
                );
                let with_q = t >= q_start;
                let stride_kvq = if with_q { 3 * D } else { 2 * D };
                q8_blk4_mat::<D>(
                    w,
                    loff + L_TIME_Q,
                    q8_sum_w,
                    sw_base + SW_L_TIME_KVQ,
                    stride_kvq,
                    &s.qt,
                    2 * ch,
                    &mut s.ff_hid[..2 * ch * stride_kvq],
                );
                let mut next_active = active_idx;
                for b in 0..2usize {
                    let b_tok_off = b * ch * stride_kvq;
                    let kv_b_off = b * kv_batch_stride;
                    let q_b_off = b * q_batch_stride;
                    let mut kv_idx = active_idx;
                    for local in 0..ch {
                        let ki = t + local;
                        if row_mask[ki] == 0 {
                            continue;
                        }
                        let base_tok = b_tok_off + local * stride_kvq;
                        let k_tok = &s.ff_hid[base_tok..base_tok + D];
                        let v_tok = &s.ff_hid[base_tok + D..base_tok + 2 * D];
                        let pos = meta.pos_ids[ki];
                        let idx = pos + 1;
                        if idx >= 0 && (idx as usize) <= MAX_TOKENS {
                            let off = (idx as usize) * half;
                            let cos_h = &s.rope_cos[off..off + half];
                            let sin_h = &s.rope_sin[off..off + half];
                            for h in 0..HEADS {
                                let dst_off = kv_b_off + h * head_stride + kv_idx * HEAD_DIM;
                                rms_norm_rope_head_copy(
                                    w,
                                    loff + L_TIME_KNORM,
                                    &k_tok[h * HEAD_DIM..(h + 1) * HEAD_DIM],
                                    &mut s.k[dst_off..dst_off + HEAD_DIM],
                                    cos_h,
                                    sin_h,
                                    1.0,
                                );
                                s.v[dst_off..dst_off + HEAD_DIM].copy_from_slice(&v_tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                            }
                        } else {
                            for h in 0..HEADS {
                                let dst_off = kv_b_off + h * head_stride + kv_idx * HEAD_DIM;
                                let kh = &mut s.k[dst_off..dst_off + HEAD_DIM];
                                kh.copy_from_slice(&k_tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                                rms_norm_inplace_head(w, loff + L_TIME_KNORM, kh, 1.0);
                                apply_time_rope_head_fallback(kh, pos, &s.speeds);
                                s.v[dst_off..dst_off + HEAD_DIM].copy_from_slice(&v_tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                            }
                        }
                        kv_idx += 1;
                    }
                    next_active = kv_idx;
                    if with_q {
                        for qi in 0..ch {
                            let q_tok = t - q_start + qi;
                            let pos = meta.pos_ids[t + qi];
                            let idx = pos + 1;
                            let q_src_base = b_tok_off + qi * 3 * D + 2 * D;
                            let tok = &s.ff_hid[q_src_base..q_src_base + D];
                            if idx >= 0 && (idx as usize) <= MAX_TOKENS {
                                let off = (idx as usize) * half;
                                let cos_h = &s.rope_cos[off..off + half];
                                let sin_h = &s.rope_sin[off..off + half];
                                for h in 0..HEADS {
                                    let dst_off = q_b_off + h * q_head_stride + q_tok * HEAD_DIM;
                                    rms_norm_rope_head_copy(
                                        w,
                                        loff + L_TIME_QNORM,
                                        &tok[h * HEAD_DIM..(h + 1) * HEAD_DIM],
                                        &mut s.q_buf[dst_off..dst_off + HEAD_DIM],
                                        cos_h,
                                        sin_h,
                                        logn_gains[h],
                                    );
                                }
                            } else {
                                for h in 0..HEADS {
                                    let dst_off = q_b_off + h * q_head_stride + q_tok * HEAD_DIM;
                                    let sh = &mut s.q_buf[dst_off..dst_off + HEAD_DIM];
                                    sh.copy_from_slice(&tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                                    rms_norm_inplace_head(w, loff + L_TIME_QNORM, sh, logn_gains[h]);
                                    apply_time_rope_head_fallback(sh, pos, &s.speeds);
                                }
                            }
                        }
                    }
                }
                active_idx = next_active;
                t += ch;
            }

            sdpa_heads_all_hm_inplace::<{ 2 * HEADS }>(&mut s.q_buf[..2 * n_out * D], &s.k, &s.v, n_out, n_active, &mut s.scores);

            let mut qi_base = 0;
            while qi_base < n_out {
                let ch = (n_out - qi_base).min(half_tile);
                let src_tok = q_start + qi_base;
                s.qt.prepare_hm_paired(n_out, &s.q_buf[..2 * n_out * D], qi_base, ch);
                q8_blk4_mat::<D>(w, loff + L_TIME_O, q8_sum_w, sw_base + SW_L_TIME_O, D, &s.qt, 2 * ch, &mut s.tmp[..2 * ch * D]);
                if is_very_last {
                    let pos_src_base = pos_row_off + src_tok * D;
                    let pos_dst_base = r * n_out * D + qi_base * D;
                    let neg_src_base = neg_row_off + src_tok * D;
                    let neg_dst_base = n_rows * cur_tokens * D + r * n_out * D + qi_base * D;
                    for i in 0..ch * D {
                        s.state[pos_dst_base + i] = s.state[pos_src_base + i] + s.tmp[i];
                    }
                    for i in 0..ch * D {
                        s.state[neg_dst_base + i] = s.state[neg_src_base + i] + s.tmp[ch * D + i];
                    }
                } else {
                    add_slice(
                        &mut s.state[pos_row_off + src_tok * D..pos_row_off + (src_tok + ch) * D],
                        &s.tmp[..ch * D],
                    );
                    add_slice(
                        &mut s.state[neg_row_off + src_tok * D..neg_row_off + (src_tok + ch) * D],
                        &s.tmp[ch * D..2 * ch * D],
                    );
                }
                qi_base += ch;
            }
        }
        if is_very_last {
            let n_elem = n_rows * n_out * D;
            s.state.copy_within(n_rows * cur_tokens * D..n_rows * cur_tokens * D + n_elem, n_elem);
        }
        cur_tokens = n_out;

        // 2. GroupSelfAttention (pos and neg isolated)
        if n_rows == 1 {
            let ng = D / 64;
            let ov_vals = &group_ov_vals[li * D * D..(li + 1) * D * D];
            let ov_scales = &group_ov_scales[li * D * ng..(li + 1) * D * ng];
            let total_tok = 2 * cur_tokens;
            let mut t = 0;
            while t < total_tok {
                let ch = (total_tok - t).min(TILE);
                rms_norm_prepare_qt_i16::<D>(w, loff + L_GRP_NORM, &s.state[t * D..(t + ch) * D], ch, &mut s.qt);
                q12_blk4_mat_add_prepared::<D, D>(ov_scales, ov_vals, &s.qt, ch, &mut s.state[t * D..(t + ch) * D]);
                t += ch;
            }
        } else {
            if !is_very_last {
                compute_series_phase(
                    w,
                    loff + L_GRP_PHASE,
                    &s.state[..n_rows * total_tokens * D],
                    n_rows,
                    total_tokens,
                    &meta.ctx_mask,
                    meta.num_ctx_patches,
                    meta.num_text_tokens,
                    &s.speeds,
                    &mut s.phase_cos[..phase_stride],
                    &mut s.phase_sin[..phase_stride],
                );
                compute_series_phase(
                    w,
                    loff + L_GRP_PHASE,
                    &s.state[n_rows * total_tokens * D..],
                    n_rows,
                    total_tokens,
                    &meta.ctx_mask,
                    meta.num_ctx_patches,
                    meta.num_text_tokens,
                    &s.speeds,
                    &mut s.phase_cos[phase_stride..2 * phase_stride],
                    &mut s.phase_sin[phase_stride..2 * phase_stride],
                );
            }
            let unturned = if is_very_last { 0 } else { meta.num_text_tokens };
            let mask_offset = if is_very_last { total_tokens - f } else { 0 };

            let b_pos_max = (TILE / 2) / n_rows;
            let k_hm_off = TILE * D;
            let v_hm_off = TILE * D;
            let mut pos_idx = [0usize; TILE / 2];
            let mut pos_kept = [0usize; TILE / 2];
            let mut g_mask = [0u8; (TILE / 2) * MAX_ROWS];
            let mut t = 0;
            while t < cur_tokens {
                let mut b_pos = 0usize;
                while t < cur_tokens && b_pos < b_pos_max {
                    let mut n_kept = 0usize;
                    for r in 0..n_rows {
                        let m = meta.attn_mask[r * total_tokens + mask_offset + t];
                        g_mask[b_pos * n_rows + r] = m;
                        if m != 0 {
                            n_kept += 1;
                        }
                    }
                    if n_kept > 0 {
                        pos_idx[b_pos] = t;
                        pos_kept[b_pos] = n_kept;
                        b_pos += 1;
                    }
                    t += 1;
                }
                if b_pos == 0 {
                    break;
                }
                let ntok = b_pos * n_rows;
                let ntok_pair = 2 * ntok;
                for b in 0..2usize {
                    let b_row_off = b * n_rows;
                    let b_tok_off = b * ntok;
                    for p in 0..b_pos {
                        let pt = pos_idx[p];
                        for r in 0..n_rows {
                            let dst = (b_tok_off + p * n_rows + r) * D;
                            let src = ((b_row_off + r) * cur_tokens + pt) * D;
                            s.tmp[dst..dst + D].copy_from_slice(&s.state[src..src + D]);
                        }
                    }
                }
                rms_norm_prepare_qt::<D>(w, loff + L_GRP_NORM, &s.tmp[..ntok_pair * D], ntok_pair, &mut s.qt);
                q8_blk4_mat::<D>(w, loff + L_GRP_Q, q8_sum_w, sw_base + SW_L_GRP_KVQ, 3 * D, &s.qt, ntok_pair, &mut s.ff_hid[..ntok_pair * 3 * D]);
                for tok_i in 0..ntok_pair {
                    let src = tok_i * 3 * D;
                    let dst = tok_i * D;
                    s.k[dst..dst + D].copy_from_slice(&s.ff_hid[src..src + D]);
                    s.v[dst..dst + D].copy_from_slice(&s.ff_hid[src + D..src + 2 * D]);
                    s.q_buf[dst..dst + D].copy_from_slice(&s.ff_hid[src + 2 * D..src + 3 * D]);
                }

                for b in 0..2usize {
                    let b_tok_off = b * ntok;
                    let phase_b_off = b * phase_stride;
                    for p in 0..b_pos {
                        let n_active = pos_kept[p];
                        let base_tok = b_tok_off + p * n_rows;
                        let g_off = p * n_rows;
                        if n_active == 1 {
                            let mut active_r = 0usize;
                            for r in 0..n_rows {
                                if g_mask[g_off + r] != 0 {
                                    active_r = r;
                                    break;
                                }
                            }
                            let v_src = (base_tok + active_r) * D;
                            for r in 0..n_rows {
                                let q_dst = (base_tok + r) * D;
                                s.q_buf[q_dst..q_dst + D].copy_from_slice(&s.v[v_src..v_src + D]);
                            }
                            continue;
                        }
                        let head_stride = n_active * HEAD_DIM;
                        let g_logn = 1.0 + ((n_active as f32) / LOGN_REF_GROUP).ln() / LOGN_REF_GROUP.ln();
                        let turn_now = pos_idx[p] >= unturned;

                        for r in 0..n_rows {
                            for h in 0..HEADS {
                                let gain = read_f32_le(w, loff + L_GRP_LOGN + h * 4);
                                let qh = &mut s.q_buf[(base_tok + r) * D + h * HEAD_DIM..(base_tok + r) * D + (h + 1) * HEAD_DIM];
                                rms_norm_inplace_head(w, loff + L_GRP_QNORM, qh, g_logn * gain);
                                if turn_now {
                                    let pb = phase_b_off + (r * HEADS + h) * half;
                                    apply_series_phase_head(qh, &s.phase_cos[pb..pb + half], &s.phase_sin[pb..pb + half]);
                                }
                            }
                        }

                        let (k_batch, k_hm) = s.k.split_at_mut(k_hm_off);
                        let (v_batch, v_hm) = s.v.split_at_mut(v_hm_off);
                        let mut k_idx = 0usize;
                        for r in 0..n_rows {
                            if g_mask[g_off + r] == 0 {
                                continue;
                            }
                            let k_tok = &mut k_batch[(base_tok + r) * D..(base_tok + r + 1) * D];
                            let v_tok = &v_batch[(base_tok + r) * D..(base_tok + r + 1) * D];
                            for h in 0..HEADS {
                                let kh = &mut k_tok[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                                rms_norm_inplace_head(w, loff + L_GRP_KNORM, kh, 1.0);
                                if turn_now {
                                    let pb = phase_b_off + (r * HEADS + h) * half;
                                    apply_series_phase_head(kh, &s.phase_cos[pb..pb + half], &s.phase_sin[pb..pb + half]);
                                }
                                let dst_off = h * head_stride + k_idx * HEAD_DIM;
                                k_hm[dst_off..dst_off + HEAD_DIM].copy_from_slice(kh);
                                v_hm[dst_off..dst_off + HEAD_DIM].copy_from_slice(&v_tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                            }
                            k_idx += 1;
                        }

                        sdpa_heads_hm_inplace(
                            &mut s.q_buf[base_tok * D..(base_tok + n_rows) * D],
                            k_hm,
                            v_hm,
                            n_rows,
                            n_active,
                            &mut s.scores,
                        );
                    }
                }

                s.qt.prepare_u7(D, &s.q_buf[..ntok_pair * D], ntok_pair);
                q8_blk4_mat::<D>(w, loff + L_GRP_O, q8_sum_w, sw_base + SW_L_GRP_O, D, &s.qt, ntok_pair, &mut s.tmp[..ntok_pair * D]);
                for b in 0..2usize {
                    let b_row_off = b * n_rows;
                    let b_tok_off = b * ntok;
                    for p in 0..b_pos {
                        let pt = pos_idx[p];
                        for r in 0..n_rows {
                            let src = (b_tok_off + p * n_rows + r) * D;
                            add_slice(
                                &mut s.state[((b_row_off + r) * cur_tokens + pt) * D..((b_row_off + r) * cur_tokens + pt + 1) * D],
                                &s.tmp[src..src + D],
                            );
                        }
                    }
                }
            }
        }

        // 3. FeedForward (contiguous over 2 * n_rows * cur_tokens)
        let total_tok = 2 * n_rows * cur_tokens;
        let mut t = 0;
        while t < total_tok {
            let chunk = (total_tok - t).min(TILE);
            rms_norm_prepare_qt::<D>(w, loff + L_FF_NORM, &s.state[t * D..(t + chunk) * D], chunk, &mut s.qt);
            q8_blk4_mat::<D>(w, loff + L_FF_WI, q8_sum_w, sw_base + SW_L_FF_WI, FF, &s.qt, chunk, &mut s.ff_hid[..chunk * FF]);
            silu_prepare_qt::<FF>(&mut s.ff_hid[..chunk * FF], chunk, &mut s.qt);
            q8_blk4_mat::<FF>(w, loff + L_FF_WO, q8_sum_w, sw_base + SW_L_FF_WO, D, &s.qt, chunk, &mut s.tmp[..chunk * D]);
            add_slice(&mut s.state[t * D..(t + chunk) * D], &s.tmp[..chunk * D]);
            t += chunk;
        }
    }
    cur_tokens
}

// --- Front Embedding Stage (HAS_FRONT) ---

#[cfg(any(feature = "c3-mini", feature = "c3-small-front"))]
fn run_front_stage(
    w: &[u8],
    n_rows: usize,
    n_targets: usize,
    ctx_len: usize,
    horizon: usize,
    has_text: bool,
    has_agg: bool,
    ctx_buf: &[f32],
    fut_cov_buf: &[f32],
    text_embeds_buf: &[f32],
    text_counts: &[u32; MAX_ROWS],
    row_tags: &[i32; MAX_ROWS],
    scale_hints: &[f32; MAX_ROWS],
    agg_mask_in: &[u8; MAX_HORIZON],
    meta: &mut RunMeta,
    s: &mut Scratch,
    #[cfg(feature = "c3-mini")] fp32_4out: &[f32],
    #[cfg(feature = "c3-mini")] q8_sum_w: &[i16],
) -> bool {
    run_front_stage_inner(
        w,
        n_rows,
        n_targets,
        ctx_len,
        horizon,
        has_text,
        has_agg,
        ctx_buf,
        fut_cov_buf,
        text_embeds_buf,
        text_counts,
        row_tags,
        scale_hints,
        agg_mask_in,
        meta,
        s,
        None,
        false,
        #[cfg(feature = "c3-mini")]
        fp32_4out,
        #[cfg(feature = "c3-mini")]
        q8_sum_w,
    )
}

#[cfg(any(feature = "c3-mini", feature = "c3-small-front"))]
#[inline(never)]
fn run_front_stage_inner(
    w: &[u8],
    n_rows: usize,
    n_targets: usize,
    ctx_len: usize,
    horizon: usize,
    has_text: bool,
    has_agg: bool,
    ctx_buf: &[f32],
    fut_cov_buf: &[f32],
    text_embeds_buf: &[f32],
    text_counts: &[u32; MAX_ROWS],
    row_tags: &[i32; MAX_ROWS],
    scale_hints: &[f32; MAX_ROWS],
    agg_mask_in: &[u8; MAX_HORIZON],
    meta: &mut RunMeta,
    s: &mut Scratch,
    mut frame_cache: Option<(&mut [[f32; FRAME_IN]; MAX_ROWS], bool)>,
    is_upsampled: bool,
    #[cfg(feature = "c3-mini")] fp32_4out: &[f32],
    #[cfg(feature = "c3-mini")] q8_sum_w: &[i16],
) -> bool {
    #[cfg(not(feature = "c3-mini"))]
    let fp32_4out: &[f32] = &[];
    if !(1..=MAX_ROWS).contains(&n_rows)
        || !(1..=MAX_TARGETS).contains(&n_targets)
        || n_targets > n_rows
        || !(1..=MAX_CONTEXT).contains(&ctx_len)
        || !(1..=MAX_HORIZON).contains(&horizon)
        || n_targets * horizon > MAX_TARGET_HORIZON
    {
        return false;
    }

    let c = ctx_len.div_ceil(PATCH);
    let f = horizon.div_ceil(PATCH);
    let any_tags = has_text && (0..n_rows).any(|r| row_tags[r] >= 0);
    let max_text_slots = if !has_text {
        1
    } else {
        let mut mx = 1usize;
        for r in 0..n_rows {
            let cnt = text_counts[r] as usize;
            if cnt > MAX_TEXT_SLOTS - 1 {
                return false;
            }
            mx = mx.max(cnt + usize::from(any_tags));
        }
        mx
    };
    let num_text_tokens = 1 + max_text_slots + 1; // [task_sentinel, text_slots..., frame_token]
    let total_tokens = num_text_tokens + c + 1 + f;
    if total_tokens > MAX_TOKENS || n_rows * total_tokens > MAX_ROW_TOKENS {
        return false;
    }

    meta.n_rows = n_rows;
    meta.n_targets = n_targets;
    meta.total_tokens = total_tokens;
    meta.num_ctx_patches = c;
    meta.num_out_patches = f;
    meta.num_text_tokens = num_text_tokens;
    meta.horizon = horizon;
    meta.has_agg = has_agg;
    if has_agg {
        meta.agg_mask[..horizon].copy_from_slice(&agg_mask_in[..horizon]);
    }

    let padding = c * PATCH - ctx_len;
    let mut sentinel = [0.0f32; D];
    let mut reg_tok = [0.0f32; D];
    for j in 0..D {
        sentinel[j] = read_f32_le(w, OFF_TEXT_SENTINEL + j * 4);
        reg_tok[j] = read_f32_le(w, OFF_REG + j * 4);
    }

    // Track per-row text embedding offset inside flat text_embeds_buf
    let mut text_offsets = [0usize; MAX_ROWS];
    let mut running_tv = 0usize;
    if has_text {
        for r in 0..n_rows {
            text_offsets[r] = running_tv;
            running_tv += text_counts[r] as usize;
        }
        if running_tv > MAX_TOTAL_TEXT_VECS {
            return false;
        }
    }

    // Per-row InstanceNorm + patching + FrameToken + TextPrefix (stream patches directly into s.state!)
    let mut patches = [0.0f32; TILE * IN_WIDTH];
    let mut first_obs_group = usize::MAX;

    for r in 0..n_rows {
        let row_ctx = &ctx_buf[r * ctx_len..(r + 1) * ctx_len];
        let skip = has_text && row_tags[r] >= 0;
        meta.skip[r] = u8::from(skip);

        let (loc, scale) = if skip {
            (0.0f32, 1.0f32)
        } else {
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &v in row_ctx {
                if v.is_finite() {
                    sum += v as f64;
                    cnt += 1;
                    if v < lo { lo = v; }
                    if v > hi { hi = v; }
                }
            }
            let (mut loc_v, mut sc_v) = if cnt == 0 {
                (0.0f32, 1.0f32)
            } else if lo == hi {
                (hi, 1e-5f32)
            } else {
                let m = (sum / (cnt as f64)) as f32;
                let mut vs = 0.0f64;
                for &v in row_ctx {
                    if v.is_finite() {
                        let d = (v as f64) - (m as f64);
                        vs += d * d;
                    }
                }
                let sd = (vs / (cnt as f64)).sqrt() as f32;
                (m, if sd == 0.0 { 1e-5 } else { sd })
            };
            if has_text && scale_hints[r].is_finite() {
                let far = (scale_hints[r] - loc_v).abs();
                if far > SCALE_HINT_DISTANCE * sc_v {
                    sc_v = far / SCALE_HINT_TARGET_DISTANCE;
                }
            }
            if !loc_v.is_finite() { loc_v = 0.0; }
            (loc_v, sc_v)
        };
        meta.loc[r] = loc;
        meta.scale[r] = scale;

        let row_st = &mut s.state[r * total_tokens * D..(r + 1) * total_tokens * D];

        // Embed context patches directly into row_st[num_text_tokens .. num_text_tokens + c] in TILE chunks
        let mut p_base = 0;
        while p_base < c {
            let ch = (c - p_base).min(TILE);
            patches[..ch * IN_WIDTH].fill(0.0);
            for lp in 0..ch {
                let p = p_base + lp;
                let mut any_obs = false;
                if is_upsampled {
                    let c_patch = (c * PATCH) as f32;
                    for j in (0..PATCH).step_by(4) {
                        let t = p * PATCH + j;
                        let off = lp * IN_WIDTH + j;
                        for k in 0..4 {
                            patches[off + k] = ((t + k) as f32 - c_patch) / TIME_ENC_SCALE;
                        }
                        if t >= padding && row_ctx[t - padding].is_finite() {
                            any_obs = true;
                            let z = (row_ctx[t - padding] - loc) / scale;
                            let az = if skip { z } else { z.asinh() };
                            patches[off + PATCH..off + PATCH + 4].fill(az);
                            patches[off + 2 * PATCH..off + 2 * PATCH + 4].fill(1.0);
                        }
                    }
                } else {
                    for j in 0..PATCH {
                        let t = p * PATCH + j;
                        let off = lp * IN_WIDTH + j;
                        patches[off] = (t as f32 - (c * PATCH) as f32) / TIME_ENC_SCALE;
                        if t >= padding && row_ctx[t - padding].is_finite() {
                            any_obs = true;
                            let z = (row_ctx[t - padding] - loc) / scale;
                            patches[off + PATCH] = if skip { z } else { z.asinh() };
                            patches[off + 2 * PATCH] = 1.0;
                        }
                    }
                }
                meta.ctx_mask[r * c + p] = u8::from(any_obs);
                meta.attn_mask[r * total_tokens + num_text_tokens + p] = u8::from(any_obs);
                if any_obs && p < first_obs_group {
                    first_obs_group = p;
                }
            }
            let dst_off = (num_text_tokens + p_base) * D;
            #[cfg(feature = "c3-mini")]
            let (in_hid_w, in_res_w) = (&fp32_4out[FP32_IN_HID..], &fp32_4out[FP32_IN_RES..]);
            #[cfg(not(feature = "c3-mini"))]
            let (in_hid_w, in_res_w) = (fp32_4out, fp32_4out);
            io_mat_bias::<IN_WIDTH>(w, OFF_IN_HID_W, OFF_IN_HID_B, in_hid_w, FF, &patches[..ch * IN_WIDTH], ch, &mut s.ff_hid[..ch * FF], false);
            if IO_INNER_Q8 {
                #[cfg(feature = "c3-mini")]
                {
                    silu_prepare_qt::<FF>(&mut s.ff_hid[..ch * FF], ch, &mut s.qt);
                    q8_blk4_mat::<FF>(w, OFF_IN_OUT_W, q8_sum_w, SW_IN_OUT, D, &s.qt, ch, &mut row_st[dst_off..dst_off + ch * D]);
                }
                #[cfg(not(feature = "c3-mini"))]
                {
                    silu_inplace(&mut s.ff_hid[..ch * FF]);
                    s.qt.prepare(FF, &s.ff_hid[..ch * FF], ch);
                    q8_mat_prepared::<FF>(w, OFF_IN_OUT_W, D, &s.qt, ch, &mut row_st[dst_off..dst_off + ch * D]);
                }
                add_bias_bytes(&mut row_st[dst_off..dst_off + ch * D], ch, D, w, OFF_IN_OUT_B);
            } else {
                silu_inplace(&mut s.ff_hid[..ch * FF]);
                fp16_mat_bias(w, OFF_IN_OUT_W, OFF_IN_OUT_B, FF, D, &s.ff_hid[..ch * FF], ch, &mut row_st[dst_off..dst_off + ch * D], false);
            }
            io_mat_bias::<IN_WIDTH>(w, OFF_IN_RES_W, OFF_IN_RES_B, in_res_w, D, &patches[..ch * IN_WIDTH], ch, &mut row_st[dst_off..dst_off + ch * D], true);
            p_base += ch;
        }

        // [REG] token + mask
        row_st[(num_text_tokens + c) * D..(num_text_tokens + c + 1) * D].copy_from_slice(&reg_tok);
        meta.attn_mask[r * total_tokens + num_text_tokens + c] = 1;

        // Embed future patches directly into row_st[num_text_tokens + c + 1 ..] in TILE chunks
        let row_fut = &fut_cov_buf[r * horizon..(r + 1) * horizon];
        let mut f_base = 0;
        while f_base < f {
            let ch = (f - f_base).min(TILE);
            patches[..ch * IN_WIDTH].fill(0.0);
            for lp in 0..ch {
                let p = f_base + lp;
                if is_upsampled {
                    for j in (0..PATCH).step_by(4) {
                        let step = p * PATCH + j;
                        let off = lp * IN_WIDTH + j;
                        for k in 0..4 {
                            patches[off + k] = ((step + k) as f32) / TIME_ENC_SCALE;
                        }
                        let is_known = step < horizon && row_fut[step].is_finite();
                        if r < n_targets && step < horizon {
                            let end = (step + 4).min(horizon);
                            meta.fut_cov_mask[r * horizon + step..r * horizon + end].fill(u8::from(is_known));
                        }
                        if is_known {
                            let z = (row_fut[step] - loc) / scale;
                            let az = if skip { z } else { z.asinh() };
                            patches[off + PATCH..off + PATCH + 4].fill(az);
                            patches[off + 2 * PATCH..off + 2 * PATCH + 4].fill(1.0);
                        }
                    }
                } else {
                    for j in 0..PATCH {
                        let step = p * PATCH + j;
                        let off = lp * IN_WIDTH + j;
                        patches[off] = (step as f32) / TIME_ENC_SCALE;
                        let is_known = step < horizon && row_fut[step].is_finite();
                        if r < n_targets && step < horizon {
                            meta.fut_cov_mask[r * horizon + step] = u8::from(is_known);
                        }
                        if is_known {
                            let z = (row_fut[step] - loc) / scale;
                            patches[off + PATCH] = if skip { z } else { z.asinh() };
                            patches[off + 2 * PATCH] = 1.0;
                        }
                    }
                }
                meta.attn_mask[r * total_tokens + num_text_tokens + c + 1 + p] = 1;
            }
            let dst_off = (num_text_tokens + c + 1 + f_base) * D;
            #[cfg(feature = "c3-mini")]
            let (in_hid_w, in_res_w) = (&fp32_4out[FP32_IN_HID..], &fp32_4out[FP32_IN_RES..]);
            #[cfg(not(feature = "c3-mini"))]
            let (in_hid_w, in_res_w) = (fp32_4out, fp32_4out);
            io_mat_bias::<IN_WIDTH>(w, OFF_IN_HID_W, OFF_IN_HID_B, in_hid_w, FF, &patches[..ch * IN_WIDTH], ch, &mut s.ff_hid[..ch * FF], false);
            if IO_INNER_Q8 {
                #[cfg(feature = "c3-mini")]
                {
                    silu_prepare_qt::<FF>(&mut s.ff_hid[..ch * FF], ch, &mut s.qt);
                    q8_blk4_mat::<FF>(w, OFF_IN_OUT_W, q8_sum_w, SW_IN_OUT, D, &s.qt, ch, &mut row_st[dst_off..dst_off + ch * D]);
                }
                #[cfg(not(feature = "c3-mini"))]
                {
                    silu_inplace(&mut s.ff_hid[..ch * FF]);
                    s.qt.prepare(FF, &s.ff_hid[..ch * FF], ch);
                    q8_mat_prepared::<FF>(w, OFF_IN_OUT_W, D, &s.qt, ch, &mut row_st[dst_off..dst_off + ch * D]);
                }
                add_bias_bytes(&mut row_st[dst_off..dst_off + ch * D], ch, D, w, OFF_IN_OUT_B);
            } else {
                silu_inplace(&mut s.ff_hid[..ch * FF]);
                fp16_mat_bias(w, OFF_IN_OUT_W, OFF_IN_OUT_B, FF, D, &s.ff_hid[..ch * FF], ch, &mut row_st[dst_off..dst_off + ch * D], false);
            }
            io_mat_bias::<IN_WIDTH>(w, OFF_IN_RES_W, OFF_IN_RES_B, in_res_w, D, &patches[..ch * IN_WIDTH], ch, &mut row_st[dst_off..dst_off + ch * D], true);
            f_base += ch;
        }

        // Slot 0: task sentinel
        row_st[..D].copy_from_slice(&sentinel);
        meta.attn_mask[r * total_tokens] = 1;

        // Slots 1..1+max_text_slots: text tokens (or sentinel)
        if !has_text {
            row_st[D..2 * D].copy_from_slice(&sentinel);
            meta.attn_mask[r * total_tokens + 1] = 1;
        } else {
            let cnt = text_counts[r] as usize;
            let tag = row_tags[r];
            let has_tag = any_tags && tag >= 0 && (tag as usize) < NUM_ROW_TAGS;
            for k in 0..cnt {
                let src_off = (text_offsets[r] + k) * TEXT_EMBED_DIM;
                s.k[k * TEXT_EMBED_DIM..(k + 1) * TEXT_EMBED_DIM]
                    .copy_from_slice(&text_embeds_buf[src_off..src_off + TEXT_EMBED_DIM]);
            }
            if has_tag {
                let tag_slot = cnt;
                let tag_off = OFF_TEXT_TAGS + (tag as usize) * TEXT_EMBED_DIM * 4;
                for j in 0..TEXT_EMBED_DIM {
                    s.k[tag_slot * TEXT_EMBED_DIM + j] = read_f32_le(w, tag_off + j * 4);
                }
            }
            let total_filled = cnt + usize::from(has_tag);
            if total_filled > 0 {
                // Project filled slots through TextPrefix.projector (Q8_G64 + SiLU) directly into row_st
                let mut st_i = 0;
                while st_i < total_filled {
                    let ch = (total_filled - st_i).min(TILE);
                    #[cfg(feature = "c3-mini")]
                    {
                        s.qt.prepare_u7(TEXT_EMBED_DIM, &s.k[st_i * TEXT_EMBED_DIM..(st_i + ch) * TEXT_EMBED_DIM], ch);
                        q8_blk4_mat::<TEXT_EMBED_DIM>(w, OFF_TEXT_PROJ_HID_W, q8_sum_w, SW_TEXT_PROJ_HID, FF, &s.qt, ch, &mut s.ff_hid[..ch * FF]);
                        add_bias_bytes(&mut s.ff_hid[..ch * FF], ch, FF, w, OFF_TEXT_PROJ_HID_B);
                        q8_blk4_mat::<TEXT_EMBED_DIM>(w, OFF_TEXT_PROJ_RES_W, q8_sum_w, SW_TEXT_PROJ_RES, D, &s.qt, ch, &mut s.tmp[..ch * D]);
                        add_bias_bytes(&mut s.tmp[..ch * D], ch, D, w, OFF_TEXT_PROJ_RES_B);
                        silu_prepare_qt::<FF>(&mut s.ff_hid[..ch * FF], ch, &mut s.qt);
                        let dst = &mut row_st[(1 + st_i) * D..(1 + st_i + ch) * D];
                        q8_blk4_mat::<FF>(w, OFF_TEXT_PROJ_OUT_W, q8_sum_w, SW_TEXT_PROJ_OUT, D, &s.qt, ch, dst);
                        add_bias_bytes(dst, ch, D, w, OFF_TEXT_PROJ_OUT_B);
                        add_slice(dst, &s.tmp[..ch * D]);
                    }
                    #[cfg(not(feature = "c3-mini"))]
                    {
                        s.qt.prepare(TEXT_EMBED_DIM, &s.k[st_i * TEXT_EMBED_DIM..(st_i + ch) * TEXT_EMBED_DIM], ch);
                        q8_mat_prepared::<TEXT_EMBED_DIM>(w, OFF_TEXT_PROJ_HID_W, FF, &s.qt, ch, &mut s.ff_hid[..ch * FF]);
                        add_bias_bytes(&mut s.ff_hid[..ch * FF], ch, FF, w, OFF_TEXT_PROJ_HID_B);
                        silu_inplace(&mut s.ff_hid[..ch * FF]);
                        q8_mat_prepared::<TEXT_EMBED_DIM>(w, OFF_TEXT_PROJ_RES_W, D, &s.qt, ch, &mut s.tmp[..ch * D]);
                        add_bias_bytes(&mut s.tmp[..ch * D], ch, D, w, OFF_TEXT_PROJ_RES_B);
                        s.qt.prepare(FF, &s.ff_hid[..ch * FF], ch);
                        let dst = &mut row_st[(1 + st_i) * D..(1 + st_i + ch) * D];
                        q8_mat_prepared::<FF>(w, OFF_TEXT_PROJ_OUT_W, D, &s.qt, ch, dst);
                        add_bias_bytes(dst, ch, D, w, OFF_TEXT_PROJ_OUT_B);
                        add_slice(dst, &s.tmp[..ch * D]);
                    }
                    st_i += ch;
                }
                for k in 0..total_filled {
                    meta.attn_mask[r * total_tokens + 1 + k] = 1;
                }
                for k in total_filled..max_text_slots {
                    row_st[(1 + k) * D..(2 + k) * D].copy_from_slice(&sentinel);
                    meta.attn_mask[r * total_tokens + 1 + k] = 0;
                }
            } else {
                // No filled slots: slot 0 visible as sentinel, rest hidden
                for k in 0..max_text_slots {
                    row_st[(1 + k) * D..(2 + k) * D].copy_from_slice(&sentinel);
                    meta.attn_mask[r * total_tokens + 1 + k] = u8::from(k == 0);
                }
            }
        }

        // Frame token at slot `num_text_tokens - 1`
        let frame_slot = num_text_tokens - 1;
        meta.attn_mask[r * total_tokens + frame_slot] = 1;
        if skip {
            row_st[frame_slot * D..(frame_slot + 1) * D].fill(0.0);
        } else {
            let mut f_in = [0.0f32; FRAME_IN];
            match &mut frame_cache {
                Some((cache, true)) => {
                    f_in = cache[r];
                    f_in[0] = -f_in[0];
                    f_in[1] = -f_in[1];
                }
                Some((cache, false)) => {
                    compute_frame_features(row_ctx, loc, scale, &mut f_in, &mut s.sort_buf);
                    cache[r] = f_in;
                }
                None => {
                    compute_frame_features(row_ctx, loc, scale, &mut f_in, &mut s.sort_buf);
                }
            }
            fp16_mat_bias(w, OFF_FRAME_HID_W, OFF_FRAME_HID_B, FRAME_IN, FF, &f_in, 1, &mut s.ff_hid[..FF], false);
            if IO_INNER_Q8 {
                #[cfg(feature = "c3-mini")]
                {
                    silu_prepare_qt::<FF>(&mut s.ff_hid[..FF], 1, &mut s.qt);
                    q8_blk4_mat::<FF>(w, OFF_FRAME_OUT_W, q8_sum_w, SW_FRAME_OUT, D, &s.qt, 1, &mut row_st[frame_slot * D..(frame_slot + 1) * D]);
                }
                #[cfg(not(feature = "c3-mini"))]
                {
                    silu_inplace(&mut s.ff_hid[..FF]);
                    s.qt.prepare(FF, &s.ff_hid[..FF], 1);
                    q8_mat_prepared::<FF>(w, OFF_FRAME_OUT_W, D, &s.qt, 1, &mut row_st[frame_slot * D..(frame_slot + 1) * D]);
                }
                add_bias_bytes(&mut row_st[frame_slot * D..(frame_slot + 1) * D], 1, D, w, OFF_FRAME_OUT_B);
            } else {
                silu_inplace(&mut s.ff_hid[..FF]);
                fp16_mat_bias(w, OFF_FRAME_OUT_W, OFF_FRAME_OUT_B, FF, D, &s.ff_hid[..FF], 1, &mut row_st[frame_slot * D..(frame_slot + 1) * D], false);
            }
            fp16_mat_bias(w, OFF_FRAME_RES_W, OFF_FRAME_RES_B, FRAME_IN, D, &f_in, 1, &mut row_st[frame_slot * D..(frame_slot + 1) * D], true);
        }
    }

    // Group anchor position_id = first_observed_patch - 1 (can be -1!)
    let anchor: i32 = if first_obs_group == usize::MAX {
        (c as i32) - 2
    } else {
        (first_obs_group as i32) - 1
    };
    for i in 0..num_text_tokens {
        meta.pos_ids[i] = anchor;
    }
    for i in 0..(c + 1 + f) {
        meta.pos_ids[num_text_tokens + i] = i as i32;
    }
    true
}

#[cfg(feature = "c3-mini")]
#[inline(never)]
fn run_front_stage_tta_batched(
    w: &[u8],
    n_rows: usize,
    n_targets: usize,
    ctx_len: usize,
    horizon: usize,
    ctx_buf: &[f32],
    fut_cov_buf: &[f32],
    meta: &mut RunMeta,
    s: &mut Scratch,
    is_upsampled: bool,
    fp32_4out: &[f32],
    q8_sum_w: &[i16],
) -> bool {
    if !(1..=MAX_ROWS).contains(&n_rows)
        || !(1..=MAX_TARGETS).contains(&n_targets)
        || n_targets > n_rows
        || !(1..=MAX_CONTEXT).contains(&ctx_len)
        || !(1..=MAX_HORIZON).contains(&horizon)
        || n_targets * horizon > MAX_TARGET_HORIZON
    {
        return false;
    }

    let c = ctx_len.div_ceil(PATCH);
    let f = horizon.div_ceil(PATCH);
    let num_text_tokens = 3usize; // [task_sentinel, text_slot0_sentinel, frame_token]
    let total_tokens = num_text_tokens + c + 1 + f;
    if total_tokens > MAX_TOKENS || n_rows * total_tokens > MAX_ROW_TOKENS {
        return false;
    }

    meta.n_rows = n_rows;
    meta.n_targets = n_targets;
    meta.total_tokens = total_tokens;
    meta.num_ctx_patches = c;
    meta.num_out_patches = f;
    meta.num_text_tokens = num_text_tokens;
    meta.horizon = horizon;
    meta.has_agg = false;

    let padding = c * PATCH - ctx_len;
    let mut sentinel = [0.0f32; D];
    let mut reg_tok = [0.0f32; D];
    for j in 0..D {
        sentinel[j] = read_f32_le(w, OFF_TEXT_SENTINEL + j * 4);
        reg_tok[j] = read_f32_le(w, OFF_REG + j * 4);
    }

    let (in_hid_w, in_res_w) = (&fp32_4out[FP32_IN_HID..], &fp32_4out[FP32_IN_RES..]);
    let half_tile = TILE / 2;
    let mut patches = [0.0f32; TILE * IN_WIDTH];
    let mut f_in_all = [[0.0f32; FRAME_IN]; 2 * MAX_ROWS];
    let mut first_obs_group = usize::MAX;

    for r in 0..n_rows {
        let row_ctx = &ctx_buf[r * ctx_len..(r + 1) * ctx_len];
        meta.skip[r] = 0;

        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in row_ctx {
            if v.is_finite() {
                sum += v as f64;
                cnt += 1;
                if v < lo { lo = v; }
                if v > hi { hi = v; }
            }
        }
        let (mut loc, sc_v) = if cnt == 0 {
            (0.0f32, 1.0f32)
        } else if lo == hi {
            (hi, 1e-5f32)
        } else {
            let m = (sum / (cnt as f64)) as f32;
            let mut vs = 0.0f64;
            for &v in row_ctx {
                if v.is_finite() {
                    let d = (v as f64) - (m as f64);
                    vs += d * d;
                }
            }
            let sd = (vs / (cnt as f64)).sqrt() as f32;
            (m, if sd == 0.0 { 1e-5 } else { sd })
        };
        if !loc.is_finite() { loc = 0.0; }
        let scale = sc_v;
        meta.loc[r] = loc;
        meta.scale[r] = scale;

        compute_frame_features(row_ctx, loc, scale, &mut f_in_all[r], &mut s.sort_buf);
        let mut f_neg = f_in_all[r];
        f_neg[0] = -f_neg[0];
        f_neg[1] = -f_neg[1];
        f_in_all[n_rows + r] = f_neg;

        let pos_row_off = r * total_tokens * D;
        let neg_row_off = (n_rows + r) * total_tokens * D;

        // Context patches (batched pos + neg)
        let mut p_base = 0;
        while p_base < c {
            let ch = (c - p_base).min(half_tile);
            patches[..ch * IN_WIDTH].fill(0.0);
            for lp in 0..ch {
                let p = p_base + lp;
                let mut any_obs = false;
                if is_upsampled {
                    let c_patch = (c * PATCH) as f32;
                    for j in (0..PATCH).step_by(4) {
                        let t = p * PATCH + j;
                        let off = lp * IN_WIDTH + j;
                        for k in 0..4 {
                            patches[off + k] = ((t + k) as f32 - c_patch) / TIME_ENC_SCALE;
                        }
                        if t >= padding && row_ctx[t - padding].is_finite() {
                            any_obs = true;
                            let az = ((row_ctx[t - padding] - loc) / scale).asinh();
                            patches[off + PATCH..off + PATCH + 4].fill(az);
                            patches[off + 2 * PATCH..off + 2 * PATCH + 4].fill(1.0);
                        }
                    }
                } else {
                    for j in 0..PATCH {
                        let t = p * PATCH + j;
                        let off = lp * IN_WIDTH + j;
                        patches[off] = (t as f32 - (c * PATCH) as f32) / TIME_ENC_SCALE;
                        if t >= padding && row_ctx[t - padding].is_finite() {
                            any_obs = true;
                            let z = (row_ctx[t - padding] - loc) / scale;
                            patches[off + PATCH] = z.asinh();
                            patches[off + 2 * PATCH] = 1.0;
                        }
                    }
                }
                meta.ctx_mask[r * c + p] = u8::from(any_obs);
                meta.attn_mask[r * total_tokens + num_text_tokens + p] = u8::from(any_obs);
                if any_obs && p < first_obs_group {
                    first_obs_group = p;
                }
            }
            let n2 = 2 * ch;
            patches.copy_within(..ch * IN_WIDTH, ch * IN_WIDTH);
            for lp in ch..n2 {
                let voff = lp * IN_WIDTH + PATCH;
                for j in 0..PATCH {
                    patches[voff + j] = -patches[voff + j];
                }
            }
            io_mat_bias::<IN_WIDTH>(w, OFF_IN_HID_W, OFF_IN_HID_B, in_hid_w, FF, &patches[..n2 * IN_WIDTH], n2, &mut s.ff_hid[..n2 * FF], false);
            silu_prepare_qt::<FF>(&mut s.ff_hid[..n2 * FF], n2, &mut s.qt);
            q8_blk4_mat::<FF>(w, OFF_IN_OUT_W, q8_sum_w, SW_IN_OUT, D, &s.qt, n2, &mut s.tmp[..n2 * D]);
            add_bias_bytes(&mut s.tmp[..n2 * D], n2, D, w, OFF_IN_OUT_B);
            io_mat_bias::<IN_WIDTH>(w, OFF_IN_RES_W, OFF_IN_RES_B, in_res_w, D, &patches[..n2 * IN_WIDTH], n2, &mut s.tmp[..n2 * D], true);

            let dst_off = (num_text_tokens + p_base) * D;
            s.state[pos_row_off + dst_off..pos_row_off + dst_off + ch * D].copy_from_slice(&s.tmp[..ch * D]);
            s.state[neg_row_off + dst_off..neg_row_off + dst_off + ch * D].copy_from_slice(&s.tmp[ch * D..n2 * D]);
            p_base += ch;
        }

        // [REG] token + mask
        let reg_off = (num_text_tokens + c) * D;
        s.state[pos_row_off + reg_off..pos_row_off + reg_off + D].copy_from_slice(&reg_tok);
        s.state[neg_row_off + reg_off..neg_row_off + reg_off + D].copy_from_slice(&reg_tok);
        meta.attn_mask[r * total_tokens + num_text_tokens + c] = 1;

        // Future patches (batched pos + neg)
        let row_fut = &fut_cov_buf[r * horizon..(r + 1) * horizon];
        let mut f_base = 0;
        while f_base < f {
            let ch = (f - f_base).min(half_tile);
            patches[..ch * IN_WIDTH].fill(0.0);
            for lp in 0..ch {
                let p = f_base + lp;
                if is_upsampled {
                    for j in (0..PATCH).step_by(4) {
                        let step = p * PATCH + j;
                        let off = lp * IN_WIDTH + j;
                        for k in 0..4 {
                            patches[off + k] = ((step + k) as f32) / TIME_ENC_SCALE;
                        }
                        let is_known = step < horizon && row_fut[step].is_finite();
                        if r < n_targets && step < horizon {
                            let end = (step + 4).min(horizon);
                            meta.fut_cov_mask[r * horizon + step..r * horizon + end].fill(u8::from(is_known));
                        }
                        if is_known {
                            let az = ((row_fut[step] - loc) / scale).asinh();
                            patches[off + PATCH..off + PATCH + 4].fill(az);
                            patches[off + 2 * PATCH..off + 2 * PATCH + 4].fill(1.0);
                        }
                    }
                } else {
                    for j in 0..PATCH {
                        let step = p * PATCH + j;
                        let off = lp * IN_WIDTH + j;
                        patches[off] = (step as f32) / TIME_ENC_SCALE;
                        let is_known = step < horizon && row_fut[step].is_finite();
                        if r < n_targets && step < horizon {
                            meta.fut_cov_mask[r * horizon + step] = u8::from(is_known);
                        }
                        if is_known {
                            let z = (row_fut[step] - loc) / scale;
                            patches[off + PATCH] = z.asinh();
                            patches[off + 2 * PATCH] = 1.0;
                        }
                    }
                }
                meta.attn_mask[r * total_tokens + num_text_tokens + c + 1 + p] = 1;
            }
            let n2 = 2 * ch;
            patches.copy_within(..ch * IN_WIDTH, ch * IN_WIDTH);
            for lp in ch..n2 {
                let voff = lp * IN_WIDTH + PATCH;
                for j in 0..PATCH {
                    patches[voff + j] = -patches[voff + j];
                }
            }
            io_mat_bias::<IN_WIDTH>(w, OFF_IN_HID_W, OFF_IN_HID_B, in_hid_w, FF, &patches[..n2 * IN_WIDTH], n2, &mut s.ff_hid[..n2 * FF], false);
            silu_prepare_qt::<FF>(&mut s.ff_hid[..n2 * FF], n2, &mut s.qt);
            q8_blk4_mat::<FF>(w, OFF_IN_OUT_W, q8_sum_w, SW_IN_OUT, D, &s.qt, n2, &mut s.tmp[..n2 * D]);
            add_bias_bytes(&mut s.tmp[..n2 * D], n2, D, w, OFF_IN_OUT_B);
            io_mat_bias::<IN_WIDTH>(w, OFF_IN_RES_W, OFF_IN_RES_B, in_res_w, D, &patches[..n2 * IN_WIDTH], n2, &mut s.tmp[..n2 * D], true);

            let dst_off = (num_text_tokens + c + 1 + f_base) * D;
            s.state[pos_row_off + dst_off..pos_row_off + dst_off + ch * D].copy_from_slice(&s.tmp[..ch * D]);
            s.state[neg_row_off + dst_off..neg_row_off + dst_off + ch * D].copy_from_slice(&s.tmp[ch * D..n2 * D]);
            f_base += ch;
        }

        // Slots 0..2: task sentinel + text slot sentinel
        s.state[pos_row_off..pos_row_off + D].copy_from_slice(&sentinel);
        s.state[pos_row_off + D..pos_row_off + 2 * D].copy_from_slice(&sentinel);
        s.state[neg_row_off..neg_row_off + D].copy_from_slice(&sentinel);
        s.state[neg_row_off + D..neg_row_off + 2 * D].copy_from_slice(&sentinel);
        meta.attn_mask[r * total_tokens] = 1;
        meta.attn_mask[r * total_tokens + 1] = 1;
        meta.attn_mask[r * total_tokens + 2] = 1;
    }

    // Batched FrameToken projection over all 2 * n_rows tokens (2 * n_rows <= 32 <= TILE)
    let n_frame = 2 * n_rows;
    let f_in_flat = f_in_all[..n_frame].as_flattened();
    fp16_mat_bias(w, OFF_FRAME_HID_W, OFF_FRAME_HID_B, FRAME_IN, FF, f_in_flat, n_frame, &mut s.ff_hid[..n_frame * FF], false);
    silu_prepare_qt::<FF>(&mut s.ff_hid[..n_frame * FF], n_frame, &mut s.qt);
    q8_blk4_mat::<FF>(w, OFF_FRAME_OUT_W, q8_sum_w, SW_FRAME_OUT, D, &s.qt, n_frame, &mut s.tmp[..n_frame * D]);
    add_bias_bytes(&mut s.tmp[..n_frame * D], n_frame, D, w, OFF_FRAME_OUT_B);
    fp16_mat_bias(w, OFF_FRAME_RES_W, OFF_FRAME_RES_B, FRAME_IN, D, f_in_flat, n_frame, &mut s.tmp[..n_frame * D], true);
    let frame_slot_off = (num_text_tokens - 1) * D;
    for r in 0..n_rows {
        let pos_dst = r * total_tokens * D + frame_slot_off;
        let neg_dst = (n_rows + r) * total_tokens * D + frame_slot_off;
        s.state[pos_dst..pos_dst + D].copy_from_slice(&s.tmp[r * D..(r + 1) * D]);
        s.state[neg_dst..neg_dst + D].copy_from_slice(&s.tmp[(n_rows + r) * D..(n_rows + r + 1) * D]);
    }

    let anchor: i32 = if first_obs_group == usize::MAX {
        (c as i32) - 2
    } else {
        (first_obs_group as i32) - 1
    };
    for i in 0..num_text_tokens {
        meta.pos_ids[i] = anchor;
    }
    for i in 0..(c + 1 + f) {
        meta.pos_ids[num_text_tokens + i] = i as i32;
    }
    true
}

// --- Back Decode + Monotone Quantiles + AggregationHead (HAS_BACK) ---

#[cfg(any(feature = "c3-mini", feature = "c3-small-back"))]
const AGG_KV_CAP: usize = (3 + MAX_OUT_PATCHES) * D;

#[cfg(any(feature = "c3-mini", feature = "c3-small-back"))]
#[inline(never)]
fn run_back_stage(
    w: &[u8],
    meta: &RunMeta,
    s: &mut Scratch,
    q_lo: usize,
    q_hi: usize,
    result_out: &mut [f32],
    agg_out: &mut [f32],
    #[cfg(feature = "c3-mini")] fp32_4out: &[f32],
    #[cfg(feature = "c3-mini")] q8_sum_w: &[i16],
) {
    #[cfg(not(feature = "c3-mini"))]
    let fp32_4out: &[f32] = &[];
    let f = meta.num_out_patches;
    let horizon = meta.horizon;
    let n_targets = meta.n_targets;
    let h_full = f * PATCH;
    let (q_lo, q_hi) = if meta.has_agg { (0, Q - 1) } else { (q_lo, q_hi) };
    let q_cnt = q_hi - q_lo + 1;
    let out_w = q_cnt * PATCH;
    let med_rel = MEDIAN_IDX - q_lo;
    let row_off = q_lo * PATCH;

    for r in 0..n_targets {
        // Normalize the f forecast tokens per target row into s.v[2 * AGG_KV_CAP .. 2 * AGG_KV_CAP + f * D]
        let f_norm_off = 2 * AGG_KV_CAP;
        rms_norm_rows::<D>(
            w,
            OFF_FINAL_NORM,
            &s.state[r * f * D..(r + 1) * f * D],
            f,
            &mut s.v[f_norm_off..f_norm_off + f * D],
        );

        // output_patch_embedding (FP16 weights, SiLU) -> s.out_raw[..f * out_w], then hoisted OUT_RES once over f tokens
        #[cfg(feature = "c3-mini")]
        let (out_out_w, out_res_w) = (
            &fp32_4out[FP32_OUT_OUT + row_off * FF..],
            &fp32_4out[FP32_OUT_RES + row_off * D..],
        );
        #[cfg(not(feature = "c3-mini"))]
        let (out_out_w, out_res_w) = (fp32_4out, fp32_4out);
        let mut pt = 0;
        while pt < f {
            let ch = (f - pt).min(TILE);
            let fn_slice = &s.v[f_norm_off + pt * D..f_norm_off + (pt + ch) * D];
            if IO_INNER_Q8 {
                #[cfg(feature = "c3-mini")]
                {
                    s.qt.prepare_u7(D, fn_slice, ch);
                    q8_blk4_mat::<D>(w, OFF_OUT_HID_W, q8_sum_w, SW_OUT_HID, FF, &s.qt, ch, &mut s.ff_hid[..ch * FF]);
                }
                #[cfg(not(feature = "c3-mini"))]
                {
                    s.qt.prepare(D, fn_slice, ch);
                    q8_mat_prepared::<D>(w, OFF_OUT_HID_W, FF, &s.qt, ch, &mut s.ff_hid[..ch * FF]);
                }
                add_bias_silu_inplace(&mut s.ff_hid[..ch * FF], ch, FF, w, OFF_OUT_HID_B);
            } else {
                fp16_mat_bias(w, OFF_OUT_HID_W, OFF_OUT_HID_B, D, FF, fn_slice, ch, &mut s.ff_hid[..ch * FF], false);
                silu_inplace(&mut s.ff_hid[..ch * FF]);
            }
            io_mat_bias::<FF>(
                w,
                OFF_OUT_OUT_W + row_off * FF * 2,
                OFF_OUT_OUT_B + row_off * 4,
                out_out_w,
                out_w,
                &s.ff_hid[..ch * FF],
                ch,
                &mut s.out_raw[pt * out_w..],
                false,
            );
            pt += ch;
        }
        io_mat_bias::<D>(
            w,
            OFF_OUT_RES_W + row_off * D * 2,
            OFF_OUT_RES_B + row_off * 4,
            out_res_w,
            out_w,
            &s.v[f_norm_off..f_norm_off + f * D],
            f,
            &mut s.out_raw[..f * out_w],
            true,
        );

        // Rearrange (f, q_cnt, P) -> (q_cnt, f*P) in s.k[AGG_KV_CAP..] and apply exact monotone softplus quantile head
        let norm_q = &mut s.k[AGG_KV_CAP..AGG_KV_CAP + q_cnt * h_full];
        for p in 0..f {
            let raw_base = p * out_w;
            let dst_step_off = p * PATCH;
            // SAFETY: Weight/bias offsets and `out_hid`/`result` slices are validated at `finish_weights` and bounded by `n_out`/`horizon`/`Q`.
            unsafe {
                let rp = s.out_raw.as_ptr().add(raw_base);
                let np = norm_q.as_mut_ptr().add(dst_step_off);
                let m_src = rp.add(med_rel * PATCH);
                let m_dst = np.add(med_rel * h_full);
                let a0 = v128_load(m_src.cast());
                let a1 = v128_load(m_src.add(4).cast());
                let a2 = v128_load(m_src.add(8).cast());
                let a3 = v128_load(m_src.add(12).cast());
                v128_store(m_dst.cast(), a0);
                v128_store(m_dst.add(4).cast(), a1);
                v128_store(m_dst.add(8).cast(), a2);
                v128_store(m_dst.add(12).cast(), a3);
                let mut acc0 = a0;
                let mut acc1 = a1;
                let mut acc2 = a2;
                let mut acc3 = a3;
                for q in (MEDIAN_IDX + 1)..=q_hi {
                    let rq = q - q_lo;
                    let sc = f32x4_splat(QUANTILE_INC_SCALE[q]);
                    let q_src = rp.add(rq * PATCH);
                    let q_dst = np.add(rq * h_full);
                    acc0 = f32x4_add(acc0, f32x4_mul(softplus_x4(v128_load(q_src.cast())), sc));
                    acc1 = f32x4_add(acc1, f32x4_mul(softplus_x4(v128_load(q_src.add(4).cast())), sc));
                    acc2 = f32x4_add(acc2, f32x4_mul(softplus_x4(v128_load(q_src.add(8).cast())), sc));
                    acc3 = f32x4_add(acc3, f32x4_mul(softplus_x4(v128_load(q_src.add(12).cast())), sc));
                    v128_store(q_dst.cast(), acc0);
                    v128_store(q_dst.add(4).cast(), acc1);
                    v128_store(q_dst.add(8).cast(), acc2);
                    v128_store(q_dst.add(12).cast(), acc3);
                }
                let mut lo0 = a0;
                let mut lo1 = a1;
                let mut lo2 = a2;
                let mut lo3 = a3;
                for q in (q_lo..MEDIAN_IDX).rev() {
                    let rq = q - q_lo;
                    let sc = f32x4_splat(QUANTILE_INC_SCALE[q]);
                    let q_src = rp.add(rq * PATCH);
                    let q_dst = np.add(rq * h_full);
                    lo0 = f32x4_sub(lo0, f32x4_mul(softplus_x4(v128_load(q_src.cast())), sc));
                    lo1 = f32x4_sub(lo1, f32x4_mul(softplus_x4(v128_load(q_src.add(4).cast())), sc));
                    lo2 = f32x4_sub(lo2, f32x4_mul(softplus_x4(v128_load(q_src.add(8).cast())), sc));
                    lo3 = f32x4_sub(lo3, f32x4_mul(softplus_x4(v128_load(q_src.add(12).cast())), sc));
                    v128_store(q_dst.cast(), lo0);
                    v128_store(q_dst.add(4).cast(), lo1);
                    v128_store(q_dst.add(8).cast(), lo2);
                    v128_store(q_dst.add(12).cast(), lo3);
                }
            }
        }

        let loc = meta.loc[r];
        let scale = meta.scale[r];
        let skip = meta.skip[r] != 0;
        let dst = &mut result_out[r * Q * horizon..(r + 1) * Q * horizon];

        // Optional AggregationHead (uses s.v[f_norm_off..] and s.k[AGG_KV_CAP..], pre-computes sinh into dst)
        if meta.has_agg {
            run_aggregation_head(
                w,
                f,
                horizon,
                &meta.agg_mask[..horizon],
                &meta.fut_cov_mask[r * horizon..(r + 1) * horizon],
                loc,
                scale,
                skip,
                s,
                &mut agg_out[r * 3 * Q..(r + 1) * 3 * Q],
                dst,
            );
        }

        // Inverse InstanceNorm + exact cummax along q_lo..=q_hi -> result_out[r, q, step]
        let v_scale = f32x4_splat(scale);
        let v_loc = f32x4_splat(loc);
        let mut step = 0usize;
        if meta.has_agg && !skip {
            // SAFETY: Weight/bias offsets and `out_hid`/`result` slices are validated at `finish_weights` and bounded by `n_out`/`horizon`/`Q`.
            unsafe {
                let dp = dst.as_mut_ptr();
                while step + 4 <= horizon {
                    let mut prev = f32x4_add(f32x4_mul(v128_load(dp.add(step).cast()), v_scale), v_loc);
                    v128_store(dp.add(step).cast(), prev);
                    for q in 1..Q {
                        let p = dp.add(q * horizon + step);
                        let val = f32x4_add(f32x4_mul(v128_load(p.cast()), v_scale), v_loc);
                        prev = f32x4_max(prev, val);
                        v128_store(p.cast(), prev);
                    }
                    step += 4;
                }
                while step < horizon {
                    let mut prev = *dp.add(step) * scale + loc;
                    *dp.add(step) = prev;
                    for q in 1..Q {
                        let p = dp.add(q * horizon + step);
                        let val = *p * scale + loc;
                        if val >= prev { prev = val; }
                        *p = prev;
                    }
                    step += 1;
                }
            }
        } else {
            let norm_q = &s.k[AGG_KV_CAP..AGG_KV_CAP + q_cnt * h_full];
            // SAFETY: Weight/bias offsets and `out_hid`/`result` slices are validated at `finish_weights` and bounded by `n_out`/`horizon`/`Q`.
            unsafe {
                let np = norm_q.as_ptr();
                let dp = dst.as_mut_ptr();
                while step + 4 <= horizon {
                    let z0 = v128_load(np.add(step).cast());
                    let u0 = if skip { z0 } else { sinh_x4(z0) };
                    let mut prev = f32x4_add(f32x4_mul(u0, v_scale), v_loc);
                    v128_store(dp.add(q_lo * horizon + step).cast(), prev);
                    for q in (q_lo + 1)..=q_hi {
                        let rq = q - q_lo;
                        let z = v128_load(np.add(rq * h_full + step).cast());
                        let u = if skip { z } else { sinh_x4(z) };
                        let val = f32x4_add(f32x4_mul(u, v_scale), v_loc);
                        prev = f32x4_max(prev, val);
                        v128_store(dp.add(q * horizon + step).cast(), prev);
                    }
                    step += 4;
                }
                while step < horizon {
                    let z0 = *np.add(step);
                    let mut prev = (if skip { z0 } else { z0.clamp(-87.0, 87.0).sinh() }) * scale + loc;
                    *dp.add(q_lo * horizon + step) = prev;
                    for q in (q_lo + 1)..=q_hi {
                        let rq = q - q_lo;
                        let z = *np.add(rq * h_full + step);
                        let val = (if skip { z } else { z.clamp(-87.0, 87.0).sinh() }) * scale + loc;
                        if val >= prev { prev = val; }
                        *dp.add(q * horizon + step) = prev;
                    }
                    step += 1;
                }
            }
        }
    }
}

#[cfg(feature = "c3-mini")]
#[inline(never)]
fn decode_back_quantiles_noagg(
    out_raw: &[f32],
    f: usize,
    pass_horizon: usize,
    q_lo: usize,
    q_hi: usize,
    loc: f32,
    scale: f32,
    norm_q_buf: &mut [f32],
    dst: &mut [f32],
) {
    let h_full = f * PATCH;
    let q_cnt = q_hi - q_lo + 1;
    let out_w = q_cnt * PATCH;
    let med_rel = MEDIAN_IDX - q_lo;
    let norm_q = &mut norm_q_buf[..q_cnt * h_full];

    for p in 0..f {
        let raw_base = p * out_w;
        let dst_step_off = p * PATCH;
        // SAFETY: Bias pointer and `dst` slice bounds are guaranteed by `q_lo <= q_hi < Q` and `n_patches * PATCH_SIZE >= horizon`.
        unsafe {
            let rp = out_raw.as_ptr().add(raw_base);
            let np = norm_q.as_mut_ptr().add(dst_step_off);
            let m_src = rp.add(med_rel * PATCH);
            let m_dst = np.add(med_rel * h_full);
            let a0 = v128_load(m_src.cast());
            let a1 = v128_load(m_src.add(4).cast());
            let a2 = v128_load(m_src.add(8).cast());
            let a3 = v128_load(m_src.add(12).cast());
            v128_store(m_dst.cast(), a0);
            v128_store(m_dst.add(4).cast(), a1);
            v128_store(m_dst.add(8).cast(), a2);
            v128_store(m_dst.add(12).cast(), a3);
            let mut acc0 = a0;
            let mut acc1 = a1;
            let mut acc2 = a2;
            let mut acc3 = a3;
            for q in (MEDIAN_IDX + 1)..=q_hi {
                let rq = q - q_lo;
                let sc = f32x4_splat(QUANTILE_INC_SCALE[q]);
                let q_src = rp.add(rq * PATCH);
                let q_dst = np.add(rq * h_full);
                acc0 = f32x4_add(acc0, f32x4_mul(softplus_x4(v128_load(q_src.cast())), sc));
                acc1 = f32x4_add(acc1, f32x4_mul(softplus_x4(v128_load(q_src.add(4).cast())), sc));
                acc2 = f32x4_add(acc2, f32x4_mul(softplus_x4(v128_load(q_src.add(8).cast())), sc));
                acc3 = f32x4_add(acc3, f32x4_mul(softplus_x4(v128_load(q_src.add(12).cast())), sc));
                v128_store(q_dst.cast(), acc0);
                v128_store(q_dst.add(4).cast(), acc1);
                v128_store(q_dst.add(8).cast(), acc2);
                v128_store(q_dst.add(12).cast(), acc3);
            }
            let mut lo0 = a0;
            let mut lo1 = a1;
            let mut lo2 = a2;
            let mut lo3 = a3;
            for q in (q_lo..MEDIAN_IDX).rev() {
                let rq = q - q_lo;
                let sc = f32x4_splat(QUANTILE_INC_SCALE[q]);
                let q_src = rp.add(rq * PATCH);
                let q_dst = np.add(rq * h_full);
                lo0 = f32x4_sub(lo0, f32x4_mul(softplus_x4(v128_load(q_src.cast())), sc));
                lo1 = f32x4_sub(lo1, f32x4_mul(softplus_x4(v128_load(q_src.add(4).cast())), sc));
                lo2 = f32x4_sub(lo2, f32x4_mul(softplus_x4(v128_load(q_src.add(8).cast())), sc));
                lo3 = f32x4_sub(lo3, f32x4_mul(softplus_x4(v128_load(q_src.add(12).cast())), sc));
                v128_store(q_dst.cast(), lo0);
                v128_store(q_dst.add(4).cast(), lo1);
                v128_store(q_dst.add(8).cast(), lo2);
                v128_store(q_dst.add(12).cast(), lo3);
            }
        }
    }

    let v_scale = f32x4_splat(scale);
    let v_loc = f32x4_splat(loc);
    let mut step = 0usize;
    // SAFETY: Bias pointer and `dst` slice bounds are guaranteed by `q_lo <= q_hi < Q` and `n_patches * PATCH_SIZE >= horizon`.
    unsafe {
        let np = norm_q.as_ptr();
        let dp = dst.as_mut_ptr();
        while step + 4 <= pass_horizon {
            let mut prev = f32x4_add(f32x4_mul(sinh_x4(v128_load(np.add(step).cast())), v_scale), v_loc);
            v128_store(dp.add(q_lo * pass_horizon + step).cast(), prev);
            for q in (q_lo + 1)..=q_hi {
                let rq = q - q_lo;
                let val = f32x4_add(f32x4_mul(sinh_x4(v128_load(np.add(rq * h_full + step).cast())), v_scale), v_loc);
                prev = f32x4_max(prev, val);
                v128_store(dp.add(q * pass_horizon + step).cast(), prev);
            }
            step += 4;
        }
        while step < pass_horizon {
            let z0 = *np.add(step);
            let mut prev = z0.clamp(-87.0, 87.0).sinh() * scale + loc;
            *dp.add(q_lo * pass_horizon + step) = prev;
            for q in (q_lo + 1)..=q_hi {
                let rq = q - q_lo;
                let z = *np.add(rq * h_full + step);
                let val = z.clamp(-87.0, 87.0).sinh() * scale + loc;
                if val >= prev { prev = val; }
                *dp.add(q * pass_horizon + step) = prev;
            }
            step += 1;
        }
    }
}

#[cfg(feature = "c3-mini")]
#[inline(never)]
fn run_back_stage_tta_batched(
    w: &[u8],
    meta: &RunMeta,
    s: &mut Scratch,
    q_lo: usize,
    q_hi: usize,
    floored: &[bool; MAX_TARGETS],
    do_upsample: bool,
    horizon: usize,
    result_out: &mut [f32],
    tta_pos_buf: &mut [f32],
    fp32_4out: &[f32],
    q8_sum_w: &[i16],
) -> bool {
    let f = meta.num_out_patches;
    let pass_horizon = meta.horizon;
    let n_rows = meta.n_rows;
    let n_targets = meta.n_targets;
    let q_cnt = q_hi - q_lo + 1;
    let out_w = q_cnt * PATCH;
    let row_off = q_lo * PATCH;
    let (out_out_w, out_res_w) = (
        &fp32_4out[FP32_OUT_OUT + row_off * FF..],
        &fp32_4out[FP32_OUT_RES + row_off * D..],
    );
    let pass_stride = Q * pass_horizon;
    let dst_stride = Q * horizon;
    let f_norm_off = 2 * AGG_KV_CAP;

    for r in 0..n_targets {
        let is_floored = floored[r];
        let n_tok = if is_floored { f } else { 2 * f };
        rms_norm_rows::<D>(
            w,
            OFF_FINAL_NORM,
            &s.state[r * f * D..(r + 1) * f * D],
            f,
            &mut s.v[f_norm_off..f_norm_off + f * D],
        );
        if !is_floored {
            rms_norm_rows::<D>(
                w,
                OFF_FINAL_NORM,
                &s.state[(n_rows + r) * f * D..(n_rows + r + 1) * f * D],
                f,
                &mut s.v[f_norm_off + f * D..f_norm_off + 2 * f * D],
            );
        }

        let mut pt = 0;
        while pt < n_tok {
            let ch = (n_tok - pt).min(TILE);
            let fn_slice = &s.v[f_norm_off + pt * D..f_norm_off + (pt + ch) * D];
            s.qt.prepare_u7(D, fn_slice, ch);
            q8_blk4_mat::<D>(w, OFF_OUT_HID_W, q8_sum_w, SW_OUT_HID, FF, &s.qt, ch, &mut s.ff_hid[..ch * FF]);
            add_bias_silu_inplace(&mut s.ff_hid[..ch * FF], ch, FF, w, OFF_OUT_HID_B);
            io_mat_bias::<FF>(
                w,
                OFF_OUT_OUT_W + row_off * FF * 2,
                OFF_OUT_OUT_B + row_off * 4,
                out_out_w,
                out_w,
                &s.ff_hid[..ch * FF],
                ch,
                &mut s.out_raw[pt * out_w..],
                false,
            );
            pt += ch;
        }
        io_mat_bias::<D>(
            w,
            OFF_OUT_RES_W + row_off * D * 2,
            OFF_OUT_RES_B + row_off * 4,
            out_res_w,
            out_w,
            &s.v[f_norm_off..f_norm_off + n_tok * D],
            n_tok,
            &mut s.out_raw[..n_tok * out_w],
            true,
        );

        decode_back_quantiles_noagg(
            &s.out_raw[..f * out_w],
            f,
            pass_horizon,
            q_lo,
            q_hi,
            meta.loc[r],
            meta.scale[r],
            &mut s.k[AGG_KV_CAP..],
            &mut tta_pos_buf[r * pass_stride..(r + 1) * pass_stride],
        );
        if !is_floored {
            decode_back_quantiles_noagg(
                &s.out_raw[f * out_w..2 * f * out_w],
                f,
                pass_horizon,
                q_lo,
                q_hi,
                -meta.loc[r],
                meta.scale[r],
                &mut s.k[AGG_KV_CAP..],
                &mut result_out[r * pass_stride..(r + 1) * pass_stride],
            );
        }
    }

    for r in 0..n_targets {
        let p_slice = &tta_pos_buf[r * pass_stride..(r + 1) * pass_stride];
        let d_slice = &mut s.v[r * dst_stride..(r + 1) * dst_stride];
        if floored[r] {
            if do_upsample {
                downsample4_rows_range(p_slice, d_slice, q_lo, q_hi, horizon);
            } else {
                d_slice[q_lo * horizon..(q_hi + 1) * horizon]
                    .copy_from_slice(&p_slice[q_lo * horizon..(q_hi + 1) * horizon]);
            }
        } else {
            let n_slice = &result_out[r * pass_stride..(r + 1) * pass_stride];
            mirror_avg_target(p_slice, n_slice, d_slice, q_lo, q_hi, horizon, do_upsample);
        }
    }
    for r in 0..n_targets {
        let r_base = r * Q * horizon;
        let lo_off = r_base + q_lo * horizon;
        let hi_off = r_base + (q_hi + 1) * horizon;
        result_out[lo_off..hi_off].copy_from_slice(&s.v[lo_off..hi_off]);
        if !result_out[lo_off..hi_off].iter().all(|v| v.is_finite()) {
            return false;
        }
    }
    true
}

#[cfg(any(feature = "c3-mini", feature = "c3-small-back"))]
#[inline(never)]
fn run_aggregation_head(
    w: &[u8],
    f: usize,
    horizon: usize,
    agg_mask: &[u8],
    fut_cov_mask: &[u8],
    loc: f32,
    scale: f32,
    skip: bool,
    s: &mut Scratch,
    out_3q: &mut [f32],     // [3, Q]: 0=sum, 1=max, 2=min
    result_dst: &mut [f32], // [Q, horizon]: pre-filled with sinh(norm_q) when !skip
) {
    let h_full = f * PATCH;
    let mut eff_mask = [0u8; MAX_HORIZON];
    let mut num_steps = 0u32;
    for t in 0..horizon {
        if agg_mask[t] != 0 && fut_cov_mask[t] == 0 {
            eff_mask[t] = 1;
            num_steps += 1;
        }
    }
    let ns_f = (num_steps.max(1)) as f32;

    // 1. masked_aggregates on normalized per-step quantiles (also caches sinh into result_dst)
    let mut per_mean = [0.0f32; Q];
    let mut per_max = [0.0f32; Q];
    let mut per_min = [0.0f32; Q];
    {
        let norm_q = &s.k[AGG_KV_CAP..AGG_KV_CAP + Q * h_full];
        for q in 0..Q {
            let nq_row = &norm_q[q * h_full..q * h_full + horizon];
            if num_steps == 0 {
                per_mean[q] = 0.0;
                per_max[q] = 0.0;
                per_min[q] = 0.0;
                if !skip {
                    let dst_row = &mut result_dst[q * horizon..(q + 1) * horizon];
                    for t in 0..horizon {
                        dst_row[t] = nq_row[t].clamp(-87.0, 87.0).sinh();
                    }
                }
            } else {
                let mut sum_val = 0.0f64;
                let mut mx = f32::NEG_INFINITY;
                let mut mn = f32::INFINITY;
                if !skip {
                    let dst_row = &mut result_dst[q * horizon..(q + 1) * horizon];
                    // SAFETY: Output slice `agg_dst` covers `3 * Q` f32s and `w` bias offsets are within `TOTAL_BYTES`.
                    unsafe {
                        let np = nq_row.as_ptr();
                        let dp = dst_row.as_mut_ptr();
                        let mut t = 0usize;
                        while t + 4 <= horizon {
                            v128_store(dp.add(t).cast(), sinh_x4(v128_load(np.add(t).cast())));
                            t += 4;
                        }
                        while t < horizon {
                            *dp.add(t) = (*np.add(t)).clamp(-87.0, 87.0).sinh();
                            t += 1;
                        }
                    }
                    for t in 0..horizon {
                        if eff_mask[t] != 0 {
                            let x = nq_row[t];
                            let v = if x.abs() <= 80.0 { dst_row[t] } else { x.clamp(-80.0, 80.0).sinh() };
                            sum_val += v as f64;
                            if x > mx { mx = x; }
                            if x < mn { mn = x; }
                        }
                    }
                } else {
                    for t in 0..horizon {
                        if eff_mask[t] == 0 {
                            continue;
                        }
                        let x = nq_row[t];
                        sum_val += x as f64;
                        if x > mx { mx = x; }
                        if x < mn { mn = x; }
                    }
                }
                let mean_v = (sum_val / (ns_f as f64)) as f32;
                per_mean[q] = if skip { mean_v } else { mean_v.asinh() };
                per_max[q] = mx;
                per_min[q] = mn;
            }
        }
    }

    // 2. Build token_block inputs in idle s.out_raw[..f * AGG_TOK_PAD]: [forecast_embeds(D), patched_mask(16), log1p(num_steps)(1), zero_pad]
    let log_steps = (num_steps as f32).ln_1p();
    let mut keep = [0u8; 3 + MAX_OUT_PATCHES];
    keep[0] = 1;
    keep[1] = 1;
    keep[2] = 1;
    {
        let (_, v_rest) = s.v.split_at_mut(AGG_KV_CAP);
        let (hidden, f_norm_slice) = v_rest.split_at_mut(AGG_KV_CAP);
        let tok_in = &mut s.out_raw[..f * AGG_TOK_PAD];
        for p in 0..f {
            let dst = &mut tok_in[p * AGG_TOK_PAD..(p + 1) * AGG_TOK_PAD];
            dst[..D].copy_from_slice(&f_norm_slice[p * D..(p + 1) * D]);
            let mut p_any = false;
            for j in 0..PATCH {
                let step = p * PATCH + j;
                if step < horizon && eff_mask[step] != 0 {
                    dst[D + j] = 1.0;
                    p_any = true;
                } else {
                    dst[D + j] = 0.0;
                }
            }
            dst[D + PATCH] = log_steps;
            dst[D + PATCH + 1..AGG_TOK_PAD].fill(0.0);
            keep[3 + p] = u8::from(p_any);
        }

        // token_block ResidualBlock(AGG_TOK_PAD -> FF -> D) -> hidden[(3..3+f)*D]
        for q_i in 0..3 {
            for j in 0..D {
                hidden[q_i * D + j] = read_f32_le(w, OFF_AGG_QUERIES + (q_i * D + j) * 4);
            }
        }
        let mut pt = 0;
        while pt < f {
            let ch = (f - pt).min(TILE);
            s.qt.prepare(AGG_TOK_PAD, &tok_in[pt * AGG_TOK_PAD..(pt + ch) * AGG_TOK_PAD], ch);
            agg_q_mat_prepared::<AGG_TOK_PAD>(w, OFF_AGG_TOK_HID_W, FF, &s.qt, ch, &mut s.ff_hid[..ch * FF]);
            add_bias_bytes(&mut s.ff_hid[..ch * FF], ch, FF, w, OFF_AGG_TOK_HID_B);
            silu_inplace(&mut s.ff_hid[..ch * FF]);
            agg_q_mat_prepared::<AGG_TOK_PAD>(w, OFF_AGG_TOK_RES_W, D, &s.qt, ch, &mut s.tmp[..ch * D]);
            add_bias_bytes(&mut s.tmp[..ch * D], ch, D, w, OFF_AGG_TOK_RES_B);
            s.qt.prepare(FF, &s.ff_hid[..ch * FF], ch);
            agg_q_mat_prepared::<FF>(w, OFF_AGG_TOK_OUT_W, D, &s.qt, ch, &mut hidden[(3 + pt) * D..(3 + pt + ch) * D]);
            add_bias_bytes(&mut hidden[(3 + pt) * D..(3 + pt + ch) * D], ch, D, w, OFF_AGG_TOK_OUT_B);
            add_slice(&mut hidden[(3 + pt) * D..(3 + pt + ch) * D], &s.tmp[..ch * D]);
            pt += ch;
        }
    }

    // 3. Two layers of TimeSelfAttention(logn=False) + FeedForward
    let seq_len = 3 + f;
    let n_active = keep[..seq_len].iter().filter(|&&m| m != 0).count();
    let head_stride = n_active * HEAD_DIM;
    let mut pos_ids = [0i32; 3 + MAX_OUT_PATCHES];
    for i in 0..seq_len {
        pos_ids[i] = (i as i32 - 2).max(0);
    }
    let k_heads = &mut s.k[..AGG_KV_CAP];
    let (v_heads, v_rest) = s.v.split_at_mut(AGG_KV_CAP);
    let (hidden, _) = v_rest.split_at_mut(AGG_KV_CAP);
    for pair in 0..2 {
        let aoff = OFF_AGG_LAYERS + pair * AGG_LAYER_STRIDE;
        let n_q = if pair == 1 { 3 } else { seq_len };
        let mut active_idx = 0usize;
        let mut t = 0;
        while t < seq_len {
            let ch = (seq_len - t).min(TILE);
            rms_norm_rows::<D>(w, aoff + A_ATTN_NORM, &hidden[t * D..(t + ch) * D], ch, &mut s.norm[..ch * D]);
            s.qt.prepare(D, &s.norm[..ch * D], ch);
            agg_q_mat_prepared::<D>(w, aoff + A_ATTN_K, D, &s.qt, ch, &mut s.tmp[..ch * D]);
            let mut k_idx = active_idx;
            for local in 0..ch {
                let ti = t + local;
                if keep[ti] == 0 {
                    continue;
                }
                let tok = &mut s.tmp[local * D..(local + 1) * D];
                for h in 0..HEADS {
                    rms_norm_inplace_head(w, aoff + A_ATTN_KNORM, &mut tok[h * HEAD_DIM..(h + 1) * HEAD_DIM], 1.0);
                }
                apply_time_rope_token(tok, pos_ids[ti], &s.rope_cos, &s.rope_sin, &s.speeds);
                for h in 0..HEADS {
                    let dst_off = h * head_stride + k_idx * HEAD_DIM;
                    k_heads[dst_off..dst_off + HEAD_DIM].copy_from_slice(&tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                }
                k_idx += 1;
            }
            agg_q_mat_prepared::<D>(w, aoff + A_ATTN_V, D, &s.qt, ch, &mut s.tmp[..ch * D]);
            let mut v_idx = active_idx;
            for local in 0..ch {
                let ti = t + local;
                if keep[ti] == 0 {
                    continue;
                }
                let tok = &s.tmp[local * D..(local + 1) * D];
                for h in 0..HEADS {
                    let dst_off = h * head_stride + v_idx * HEAD_DIM;
                    v_heads[dst_off..dst_off + HEAD_DIM].copy_from_slice(&tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                }
                v_idx += 1;
            }
            if (SINGLE_PASS_QKV || pair == 1) && t < n_q {
                let q_ch = (n_q - t).min(ch);
                let q_dst = &mut s.q_buf[t * D..(t + q_ch) * D];
                agg_q_mat_prepared::<D>(w, aoff + A_ATTN_Q, D, &s.qt, q_ch, q_dst);
                for qi in 0..q_ch {
                    let tok = &mut q_dst[qi * D..(qi + 1) * D];
                    for h in 0..HEADS {
                        rms_norm_inplace_head(w, aoff + A_ATTN_QNORM, &mut tok[h * HEAD_DIM..(h + 1) * HEAD_DIM], 1.0);
                    }
                    apply_time_rope_token(tok, pos_ids[t + qi], &s.rope_cos, &s.rope_sin, &s.speeds);
                }
            }
            active_idx = k_idx;
            t += ch;
        }
        if SINGLE_PASS_QKV || pair == 1 {
            sdpa_heads_hm_inplace(&mut s.q_buf[..n_q * D], k_heads, v_heads, n_q, n_active, &mut s.scores);
            let mut qi_base = 0;
            while qi_base < n_q {
                let ch = (n_q - qi_base).min(TILE);
                s.qt.prepare(D, &s.q_buf[qi_base * D..(qi_base + ch) * D], ch);
                agg_q_mat_prepared::<D>(w, aoff + A_ATTN_O, D, &s.qt, ch, &mut s.tmp[..ch * D]);
                add_slice(&mut hidden[qi_base * D..(qi_base + ch) * D], &s.tmp[..ch * D]);
                qi_base += ch;
            }
        } else {
            let mut qi_base = 0;
            while qi_base < n_q {
                let ch = (n_q - qi_base).min(TILE);
                rms_norm_rows::<D>(w, aoff + A_ATTN_NORM, &hidden[qi_base * D..(qi_base + ch) * D], ch, &mut s.norm[..ch * D]);
                s.qt.prepare(D, &s.norm[..ch * D], ch);
                agg_q_mat_prepared::<D>(w, aoff + A_ATTN_Q, D, &s.qt, ch, &mut s.q_buf[..ch * D]);
                for qi in 0..ch {
                    let tok = &mut s.q_buf[qi * D..(qi + 1) * D];
                    for h in 0..HEADS {
                        rms_norm_inplace_head(w, aoff + A_ATTN_QNORM, &mut tok[h * HEAD_DIM..(h + 1) * HEAD_DIM], 1.0);
                    }
                    apply_time_rope_token(tok, pos_ids[qi_base + qi], &s.rope_cos, &s.rope_sin, &s.speeds);
                }
                sdpa_heads_hm_inplace(&mut s.q_buf[..ch * D], k_heads, v_heads, ch, n_active, &mut s.scores);
                s.qt.prepare(D, &s.q_buf[..ch * D], ch);
                agg_q_mat_prepared::<D>(w, aoff + A_ATTN_O, D, &s.qt, ch, &mut s.tmp[..ch * D]);
                add_slice(&mut hidden[qi_base * D..(qi_base + ch) * D], &s.tmp[..ch * D]);
                qi_base += ch;
            }
        }

        // FeedForward
        let mut t = 0;
        while t < n_q {
            let ch = (n_q - t).min(TILE);
            rms_norm_rows::<D>(w, aoff + A_FF_NORM, &hidden[t * D..(t + ch) * D], ch, &mut s.norm[..ch * D]);
            s.qt.prepare(D, &s.norm[..ch * D], ch);
            agg_q_mat_prepared::<D>(w, aoff + A_FF_WI, FF, &s.qt, ch, &mut s.ff_hid[..ch * FF]);
            silu_inplace(&mut s.ff_hid[..ch * FF]);
            s.qt.prepare(FF, &s.ff_hid[..ch * FF], ch);
            agg_q_mat_prepared::<FF>(w, aoff + A_FF_WO, D, &s.qt, ch, &mut s.tmp[..ch * D]);
            add_slice(&mut hidden[t * D..(t + ch) * D], &s.tmp[..ch * D]);
            t += ch;
        }
    }

    // 4. final_layer_norm + output_block on the 3 query tokens -> corr [3, Q]
    rms_norm_rows::<D>(w, OFF_AGG_FINAL_NORM, &hidden[..3 * D], 3, &mut s.norm[..3 * D]);
    s.qt.prepare(D, &s.norm[..3 * D], 3);
    agg_q_mat_prepared::<D>(w, OFF_AGG_OUT_HID_W, FF, &s.qt, 3, &mut s.ff_hid[..3 * FF]);
    add_bias_bytes(&mut s.ff_hid[..3 * FF], 3, FF, w, OFF_AGG_OUT_HID_B);
    silu_inplace(&mut s.ff_hid[..3 * FF]);
    let mut corr = [0.0f32; 3 * Q];
    fp16_mat_bias(w, OFF_AGG_OUT_OUT_W, OFF_AGG_OUT_OUT_B, FF, Q, &s.ff_hid[..3 * FF], 3, &mut corr, false);
    fp16_mat_bias(w, OFF_AGG_OUT_RES_W, OFF_AGG_OUT_RES_B, D, Q, &s.norm[..3 * D], 3, &mut corr, true);

    // 5. Gated residual + clamp min <= mean <= max + inverse norm + sum=mean*num_steps + cummax
    let gate = 1.0 - 1.0 / ns_f;
    let mut prev = [f32::NEG_INFINITY; 3];
    for q in 0..Q {
        let mut mean_p = per_mean[q] + gate * corr[q];
        let max_p = per_max[q] + gate * softplus(corr[Q + q]);
        let min_p = per_min[q] - gate * softplus(corr[2 * Q + q]);
        mean_p = mean_p.max(min_p).min(max_p);
        let unscale = |z: f32| -> f32 { (if skip { z } else { z.clamp(-87.0, 87.0).sinh() }) * scale + loc };
        let vals = [unscale(mean_p) * (num_steps as f32), unscale(max_p), unscale(min_p)];
        for a in 0..3 {
            let v = if q == 0 || vals[a] >= prev[a] { vals[a] } else { prev[a] };
            prev[a] = v;
            out_3q[a * Q + q] = v;
        }
    }
}

// --- Binary Handoff Serialization (for 2-Worker small-front -> small-back) ---

const HANDOFF_MAGIC: &[u8; 8] = b"C3SHARD1";
#[cfg(feature = "c3-small-agg")]
const HANDOFF_CAP: usize = small_agg::AGG_HANDOFF_CAP;
#[cfg(not(feature = "c3-small-agg"))]
const HANDOFF_CAP: usize = if !HAS_FRONT || !HAS_BACK {
    MAX_ROW_TOKENS * D * 2 + 16_384
} else {
    0
};

#[cfg(all(feature = "c3-small-front", not(feature = "c3-mini")))]
fn serialize_handoff(meta: &RunMeta, state: &[f32], buf: &mut [u8]) -> usize {
    let mut pos = 0usize;
    let mut put = |b: &[u8]| {
        buf[pos..pos + b.len()].copy_from_slice(b);
        pos += b.len();
    };
    put(HANDOFF_MAGIC);
    for v in [
        meta.n_rows as u32,
        meta.n_targets as u32,
        meta.total_tokens as u32,
        meta.num_ctx_patches as u32,
        meta.num_out_patches as u32,
        meta.num_text_tokens as u32,
        meta.horizon as u32,
        u32::from(meta.has_agg),
    ] {
        put(&v.to_le_bytes());
    }
    for r in 0..meta.n_rows {
        put(&meta.loc[r].to_le_bytes());
        put(&meta.scale[r].to_le_bytes());
        put(&[meta.skip[r]]);
    }
    put(&meta.attn_mask[..meta.n_rows * meta.total_tokens]);
    put(&meta.ctx_mask[..meta.n_rows * meta.num_ctx_patches]);
    for i in 0..meta.total_tokens {
        put(&meta.pos_ids[i].to_le_bytes());
    }
    put(&meta.fut_cov_mask[..meta.n_targets * meta.horizon]);
    if meta.has_agg {
        put(&meta.agg_mask[..meta.horizon]);
    }
    let n_elems = meta.n_rows * meta.total_tokens * D;
    for &v in &state[..n_elems] {
        put(&f32_to_f16(v).to_le_bytes());
    }
    pos
}

#[cfg(all(feature = "c3-small-back", not(feature = "c3-mini"), not(feature = "c3-small-front")))]
fn deserialize_handoff(buf: &[u8], len: usize, meta: &mut RunMeta, state: &mut [f32]) -> bool {
    if len < 40 || len > buf.len() || &buf[..8] != HANDOFF_MAGIC {
        return false;
    }
    let mut pos = 8usize;
    let get_u32 = |p: &mut usize| -> Option<u32> {
        if *p + 4 > len { return None; }
        let v = u32::from_le_bytes(buf[*p..*p + 4].try_into().ok()?);
        *p += 4;
        Some(v)
    };
    let get_f32 = |p: &mut usize| -> Option<f32> { Some(f32::from_bits(get_u32(p)?)) };
    let Some(n_rows) = get_u32(&mut pos).map(|v| v as usize) else { return false };
    let Some(n_targets) = get_u32(&mut pos).map(|v| v as usize) else { return false };
    let Some(total_tokens) = get_u32(&mut pos).map(|v| v as usize) else { return false };
    let Some(num_ctx_patches) = get_u32(&mut pos).map(|v| v as usize) else { return false };
    let Some(num_out_patches) = get_u32(&mut pos).map(|v| v as usize) else { return false };
    let Some(num_text_tokens) = get_u32(&mut pos).map(|v| v as usize) else { return false };
    let Some(horizon) = get_u32(&mut pos).map(|v| v as usize) else { return false };
    let Some(has_agg_u) = get_u32(&mut pos) else { return false };

    if !(1..=MAX_ROWS).contains(&n_rows)
        || !(1..=MAX_TARGETS).contains(&n_targets)
        || n_targets > n_rows
        || total_tokens > MAX_TOKENS
        || n_rows * total_tokens > MAX_ROW_TOKENS
        || num_ctx_patches > MAX_CONTEXT / PATCH
        || num_out_patches > MAX_OUT_PATCHES
        || horizon == 0
        || horizon > MAX_HORIZON
        || n_targets * horizon > MAX_TARGET_HORIZON
    {
        return false;
    }
    meta.n_rows = n_rows;
    meta.n_targets = n_targets;
    meta.total_tokens = total_tokens;
    meta.num_ctx_patches = num_ctx_patches;
    meta.num_out_patches = num_out_patches;
    meta.num_text_tokens = num_text_tokens;
    meta.horizon = horizon;
    meta.has_agg = has_agg_u != 0;

    for r in 0..n_rows {
        let (Some(lo), Some(sc)) = (get_f32(&mut pos), get_f32(&mut pos)) else { return false };
        if pos >= len { return false; }
        meta.loc[r] = lo;
        meta.scale[r] = sc;
        meta.skip[r] = buf[pos];
        pos += 1;
    }
    let am_len = n_rows * total_tokens;
    let cm_len = n_rows * num_ctx_patches;
    let fc_len = n_targets * horizon;
    if pos + am_len + cm_len + total_tokens * 4 + fc_len + if meta.has_agg { horizon } else { 0 } > len {
        return false;
    }
    meta.attn_mask[..am_len].copy_from_slice(&buf[pos..pos + am_len]);
    pos += am_len;
    meta.ctx_mask[..cm_len].copy_from_slice(&buf[pos..pos + cm_len]);
    pos += cm_len;
    for i in 0..total_tokens {
        meta.pos_ids[i] = i32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap());
        pos += 4;
    }
    meta.fut_cov_mask[..fc_len].copy_from_slice(&buf[pos..pos + fc_len]);
    pos += fc_len;
    if meta.has_agg {
        meta.agg_mask[..horizon].copy_from_slice(&buf[pos..pos + horizon]);
        pos += horizon;
    }
    let n_elems = n_rows * total_tokens * D;
    if pos + n_elems * 2 != len {
        return false;
    }
    for i in 0..n_elems {
        let h = u16::from_le_bytes([buf[pos + i * 2], buf[pos + i * 2 + 1]]);
        state[i] = f16_to_f32(h);
    }
    true
}

// --- Global WASM Instance State & C ABI ---

struct State {
    weights: Vec<u8>,
    ready: bool,
    #[cfg(not(feature = "c3-small-agg"))]
    scratch: Scratch,
    #[cfg(feature = "c3-small-agg")]
    agg_scratch: small_agg::AggScratch,
    meta: RunMeta,
    // Front inputs
    context: Vec<f32>,
    future_cov: Vec<f32>,
    text_embeds: Vec<f32>,
    text_counts: [u32; MAX_ROWS],
    row_tags: [i32; MAX_ROWS],
    scale_hints: [f32; MAX_ROWS],
    agg_mask: [u8; MAX_HORIZON],
    // Handoff buffer (only allocated for sharded small-front / small-back)
    handoff: Vec<u8>,
    handoff_len: usize,
    // Back outputs
    result: Vec<f32>,
    agg_result: Vec<f32>,
    tta_pos_buf: Vec<f32>,
    q_lo: usize,
    q_hi: usize,
    #[cfg(feature = "c3-mini")]
    group_ov_vals: Vec<i16>,
    #[cfg(feature = "c3-mini")]
    group_ov_scales: Vec<f32>,
    #[cfg(feature = "c3-mini")]
    fp32_4out_buf: Vec<f32>,
    #[cfg(feature = "c3-mini")]
    q8_sum_w: Vec<i16>,
    #[cfg(feature = "c3-small-1w")]
    plan: small_1w::WeightPlan,
}

thread_local! {
    static STATE: RefCell<Option<Box<State>>> = const { RefCell::new(None) };
}

#[cold]
#[inline(never)]
fn init_state() -> Box<State> {
    Box::new(State {
        weights: Vec::new(),
        ready: false,
        #[cfg(not(feature = "c3-small-agg"))]
        scratch: Scratch::new(),
        #[cfg(feature = "c3-small-agg")]
        agg_scratch: small_agg::AggScratch::new(),
        meta: RunMeta::new(),
        context: if HAS_FRONT { vec![0.0; MAX_ROWS * MAX_CONTEXT] } else { Vec::new() },
        future_cov: if HAS_FRONT { vec![f32::NAN; MAX_ROWS * MAX_HORIZON] } else { Vec::new() },
        text_embeds: if HAS_FRONT { vec![0.0; MAX_TOTAL_TEXT_VECS * TEXT_EMBED_DIM] } else { Vec::new() },
        text_counts: [0; MAX_ROWS],
        row_tags: [-1; MAX_ROWS],
        scale_hints: [f32::NAN; MAX_ROWS],
        agg_mask: [0; MAX_HORIZON],
        #[allow(clippy::absurd_extreme_comparisons)]
        handoff: if HANDOFF_CAP > 0 { vec![0u8; HANDOFF_CAP] } else { Vec::new() },
        handoff_len: 0,
        result: if HAS_BACK { vec![0.0; Q * MAX_TARGET_HORIZON] } else { Vec::new() },
        agg_result: if HAS_BACK || cfg!(feature = "c3-small-agg") { vec![0.0; MAX_TARGETS * 3 * Q] } else { Vec::new() },
        tta_pos_buf: if VARIANT_ID == 1 { vec![0.0; Q * MAX_TARGET_HORIZON] } else { Vec::new() },
        q_lo: 0,
        q_hi: Q - 1,
        #[cfg(feature = "c3-mini")]
        group_ov_vals: Vec::new(),
        #[cfg(feature = "c3-mini")]
        group_ov_scales: Vec::new(),
        #[cfg(feature = "c3-mini")]
        fp32_4out_buf: Vec::new(),
        #[cfg(feature = "c3-mini")]
        q8_sum_w: Vec::new(),
        #[cfg(feature = "c3-small-1w")]
        plan: small_1w::WeightPlan::default(),
    })
}

#[inline(always)]
fn with_state<R>(f: impl FnOnce(&mut State) -> R) -> R {
    STATE.with_borrow_mut(|slot| {
        let s = slot.get_or_insert_with(init_state);
        f(s)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn variant_id() -> u32 {
    VARIANT_ID
}

#[unsafe(no_mangle)]
pub extern "C" fn expected_weight_bytes() -> usize {
    #[cfg(feature = "c3-small-1w")]
    {
        0
    }
    #[cfg(feature = "c3-small-agg")]
    {
        EXPECTED_BYTES
    }
    #[cfg(not(any(feature = "c3-small-1w", feature = "c3-small-agg")))]
    {
        TOTAL_BYTES
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn reserve_weights(size: usize) -> *mut u8 {
    with_state(|s| {
        #[cfg(feature = "c3-small-1w")]
        let bad = size == 0 || size > 88_000_000 || !s.weights.is_empty();
        #[cfg(feature = "c3-small-agg")]
        let bad = size != EXPECTED_BYTES || !s.weights.is_empty();
        #[cfg(not(any(feature = "c3-small-1w", feature = "c3-small-agg")))]
        let bad = size != TOTAL_BYTES || !s.weights.is_empty();
        if bad {
            return std::ptr::null_mut();
        }
        s.weights = vec![0u8; size];
        s.weights.as_mut_ptr()
    })
}

#[cfg(any(feature = "c3-mini", feature = "c3-small-agg"))]
#[inline(never)]
fn compute_q8_blk4_sum_w(w: &[u8], mat_off: usize, sum_w: &mut [i16], sum_off: usize, out_dim: usize, in_dim: usize) {
    let ng = in_dim / 64;
    let blk_bytes = ng * 264;
    let nb = out_dim / 4;
    // SAFETY: Release `assert!` verified `w` covers `mat_off + nb * blk_bytes` and `sum_w` covers `sum_off + nb * ng * 4`.
    unsafe {
        let base = w.as_ptr().add(mat_off);
        let sw_base = sum_w.as_mut_ptr().add(sum_off);
        for rb in 0..nb {
            let q_base = base.add(rb * blk_bytes + ng * 8);
            let sw_blk = sw_base.add(rb * ng * 4);
            for g in 0..ng {
                for rs in 0..4 {
                    let sr = q_base.add(g * 256 + rs * 64);
                    let q0 = v128_load(sr.cast());
                    let q1 = v128_load(sr.add(16).cast());
                    let q2 = v128_load(sr.add(32).cast());
                    let q3 = v128_load(sr.add(48).cast());
                    let p01 = i16x8_add(i16x8_extadd_pairwise_i8x16(q0), i16x8_extadd_pairwise_i8x16(q1));
                    let p23 = i16x8_add(i16x8_extadd_pairwise_i8x16(q2), i16x8_extadd_pairwise_i8x16(q3));
                    let s4 = i32x4_extadd_pairwise_i16x8(i16x8_add(p01, p23));
                    let tot = (i32x4_extract_lane::<0>(s4) + i32x4_extract_lane::<1>(s4))
                        + (i32x4_extract_lane::<2>(s4) + i32x4_extract_lane::<3>(s4));
                    *sw_blk.add(g * 4 + rs) = tot as i16;
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn finish_weights() -> i32 {
    with_state(|s| {
        #[cfg(feature = "c3-small-1w")]
        {
            if s.ready {
                return 0;
            }
            let Some(plan) = small_1w::WeightPlan::parse(&s.weights) else {
                return 0;
            };
            s.plan = plan;
            s.ready = true;
            1
        }
        #[cfg(feature = "c3-small-agg")]
        {
            if s.ready || s.weights.len() != EXPECTED_BYTES {
                return 0;
            }
            if &s.weights[0..8] != b"C3EDGE01" {
                return 0;
            }
            let variant = u32::from_le_bytes(s.weights[8..12].try_into().unwrap());
            let flags = u32::from_le_bytes(s.weights[12..16].try_into().unwrap());
            if variant != VARIANT_ID || flags != 0 {
                return 0;
            }
            s.agg_scratch.init_weights(&s.weights);
            s.ready = true;
            1
        }
        #[cfg(not(any(feature = "c3-small-1w", feature = "c3-small-agg")))]
        {
        if s.ready || s.weights.len() != TOTAL_BYTES {
            return 0;
        }
        if &s.weights[0..8] != b"C3EDGE01" {
            return 0;
        }
        let vid = u32::from_le_bytes(s.weights[8..12].try_into().unwrap());
        if vid != VARIANT_ID {
            return 0;
        }
        #[cfg(feature = "c3-mini")]
        {
            let ng = D / 64;
            let nb = D / 4;
            s.group_ov_vals = vec![0i16; NUM_LAYERS * D * D];
            s.group_ov_scales = vec![0.0f32; NUM_LAYERS * D * ng];
            s.fp32_4out_buf = vec![0.0f32; FP32_4OUT_TOTAL];
            s.q8_sum_w = vec![0i16; SW_TOTAL];
            {
                compute_q8_blk4_sum_w(&s.weights, OFF_IN_OUT_W, &mut s.q8_sum_w, SW_IN_OUT, D, FF);
                compute_q8_blk4_sum_w(&s.weights, OFF_FRAME_OUT_W, &mut s.q8_sum_w, SW_FRAME_OUT, D, FF);
                compute_q8_blk4_sum_w(&s.weights, OFF_TEXT_PROJ_HID_W, &mut s.q8_sum_w, SW_TEXT_PROJ_HID, FF, TEXT_EMBED_DIM);
                compute_q8_blk4_sum_w(&s.weights, OFF_TEXT_PROJ_OUT_W, &mut s.q8_sum_w, SW_TEXT_PROJ_OUT, D, FF);
                compute_q8_blk4_sum_w(&s.weights, OFF_TEXT_PROJ_RES_W, &mut s.q8_sum_w, SW_TEXT_PROJ_RES, D, TEXT_EMBED_DIM);
                #[allow(clippy::reversed_empty_ranges)]
    for li in 0..NUM_LAYERS {
                    let loff = OFF_LAYERS + li * LAYER_STRIDE;
                    let sw_base = SW_LAYERS + li * SW_LAYER_STRIDE;
                    compute_q8_blk4_sum_w(&s.weights, loff + L_TIME_Q, &mut s.q8_sum_w, sw_base + SW_L_TIME_KVQ, 3 * D, D);
                    compute_q8_blk4_sum_w(&s.weights, loff + L_TIME_O, &mut s.q8_sum_w, sw_base + SW_L_TIME_O, D, D);
                    compute_q8_blk4_sum_w(&s.weights, loff + L_GRP_Q, &mut s.q8_sum_w, sw_base + SW_L_GRP_KVQ, 3 * D, D);
                    compute_q8_blk4_sum_w(&s.weights, loff + L_GRP_O, &mut s.q8_sum_w, sw_base + SW_L_GRP_O, D, D);
                    compute_q8_blk4_sum_w(&s.weights, loff + L_FF_WI, &mut s.q8_sum_w, sw_base + SW_L_FF_WI, FF, D);
                    compute_q8_blk4_sum_w(&s.weights, loff + L_FF_WO, &mut s.q8_sum_w, sw_base + SW_L_FF_WO, D, FF);
                }
                compute_q8_blk4_sum_w(&s.weights, OFF_OUT_HID_W, &mut s.q8_sum_w, SW_OUT_HID, FF, D);
            }
            let blk_bytes = ng * 264;
            #[allow(clippy::reversed_empty_ranges)]
    for li in 0..NUM_LAYERS {
                let loff = OFF_LAYERS + li * LAYER_STRIDE;
                let v_blk4_off = loff + L_GRP_Q + q8_bytes(D, D); // L_GRP_V inside [K, V, Q]
                let ov_vals = &mut s.group_ov_vals[li * D * D..(li + 1) * D * D];
                let ov_scales = &mut s.group_ov_scales[li * D * ng..(li + 1) * D * ng];
                for g in 0..ng {
                    // SAFETY: Weight header and `s.weights.len() == TOTAL_BYTES` were verified above; `group_ov_vals`/`group_ov_scales` are freshly allocated to exact layer dimensions.
                    unsafe {
                        let vp_base = s.weights.as_ptr().add(v_blk4_off);
                        let ff_ptr = s.scratch.ff_hid.as_mut_ptr();
                        for kb in 0..nb {
                            let k = kb * 4;
                            let blk = vp_base.add(kb * blk_bytes);
                            let sc4 = f16x4_load_to_f32x4(blk.add(g * 8));
                            let qp = blk.add(ng * 8 + g * 256);
                            let mut c = 0;
                            while c < 64 {
                                let r0 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(i16x8_extend_low_i8x16(v128_load32_zero(qp.add(c).cast()))));
                                let r1 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(i16x8_extend_low_i8x16(v128_load32_zero(qp.add(64 + c).cast()))));
                                let r2 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(i16x8_extend_low_i8x16(v128_load32_zero(qp.add(128 + c).cast()))));
                                let r3 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(i16x8_extend_low_i8x16(v128_load32_zero(qp.add(192 + c).cast()))));
                                let t0 = i32x4_shuffle::<0, 4, 1, 5>(r0, r1);
                                let t1 = i32x4_shuffle::<2, 6, 3, 7>(r0, r1);
                                let t2 = i32x4_shuffle::<0, 4, 1, 5>(r2, r3);
                                let t3 = i32x4_shuffle::<2, 6, 3, 7>(r2, r3);
                                v128_store(ff_ptr.add(c * D + k).cast(), f32x4_mul(i32x4_shuffle::<0, 1, 4, 5>(t0, t2), sc4));
                                v128_store(ff_ptr.add((c + 1) * D + k).cast(), f32x4_mul(i32x4_shuffle::<2, 3, 6, 7>(t0, t2), sc4));
                                v128_store(ff_ptr.add((c + 2) * D + k).cast(), f32x4_mul(i32x4_shuffle::<0, 1, 4, 5>(t1, t3), sc4));
                                v128_store(ff_ptr.add((c + 3) * D + k).cast(), f32x4_mul(i32x4_shuffle::<2, 3, 6, 7>(t1, t3), sc4));
                                c += 4;
                            }
                        }
                    }
                    s.scratch.qt.prepare_u7(D, &s.scratch.ff_hid[..TILE * D], TILE);
                    q8_blk4_mat::<D>(
                        &s.weights,
                        loff + L_GRP_O,
                        &s.q8_sum_w,
                        SW_LAYERS + li * SW_LAYER_STRIDE + SW_L_GRP_O,
                        D,
                        &s.scratch.qt,
                        TILE,
                        &mut s.scratch.v[..TILE * D],
                    );
                    let mut grp_4 = [0.0f32; 4 * 64];
                    // SAFETY: Weight header and `s.weights.len() == TOTAL_BYTES` were verified above; `group_ov_vals`/`group_ov_scales` are freshly allocated to exact layer dimensions.
                    unsafe {
                        let sv = s.scratch.v.as_ptr();
                        let gp = grp_4.as_mut_ptr();
                        let ov_s_ptr = ov_scales.as_mut_ptr();
                        let ov_v_ptr = ov_vals.as_mut_ptr();
                        for rb in 0..nb {
                            let r = rb * 4;
                            let mut c = 0;
                            while c < 64 {
                                let v0 = v128_load(sv.add(c * D + r).cast());
                                let v1 = v128_load(sv.add((c + 1) * D + r).cast());
                                let v2 = v128_load(sv.add((c + 2) * D + r).cast());
                                let v3 = v128_load(sv.add((c + 3) * D + r).cast());
                                let t0 = i32x4_shuffle::<0, 4, 1, 5>(v0, v1);
                                let t1 = i32x4_shuffle::<2, 6, 3, 7>(v0, v1);
                                let t2 = i32x4_shuffle::<0, 4, 1, 5>(v2, v3);
                                let t3 = i32x4_shuffle::<2, 6, 3, 7>(v2, v3);
                                v128_store(gp.add(c).cast(), i32x4_shuffle::<0, 1, 4, 5>(t0, t2));
                                v128_store(gp.add(64 + c).cast(), i32x4_shuffle::<2, 3, 6, 7>(t0, t2));
                                v128_store(gp.add(128 + c).cast(), i32x4_shuffle::<0, 1, 4, 5>(t1, t3));
                                v128_store(gp.add(192 + c).cast(), i32x4_shuffle::<2, 3, 6, 7>(t1, t3));
                                c += 4;
                            }
                            let sc_dst = ov_s_ptr.add((rb * ng + g) * 4);
                            let val_dst = ov_v_ptr.add((rb * ng + g) * 256);
                            for rs in 0..4 {
                                let rp = gp.add(rs * 64);
                                let mut m0 = f32x4_splat(0.0);
                                let mut m1 = f32x4_splat(0.0);
                                let mut m2 = f32x4_splat(0.0);
                                let mut m3 = f32x4_splat(0.0);
                                for j in (0..64).step_by(16) {
                                    m0 = f32x4_max(m0, f32x4_abs(v128_load(rp.add(j).cast())));
                                    m1 = f32x4_max(m1, f32x4_abs(v128_load(rp.add(j + 4).cast())));
                                    m2 = f32x4_max(m2, f32x4_abs(v128_load(rp.add(j + 8).cast())));
                                    m3 = f32x4_max(m3, f32x4_abs(v128_load(rp.add(j + 12).cast())));
                                }
                                let mv = f32x4_max(f32x4_max(m0, m1), f32x4_max(m2, m3));
                                let mx = f32x4_extract_lane::<0>(mv)
                                    .max(f32x4_extract_lane::<1>(mv))
                                    .max(f32x4_extract_lane::<2>(mv))
                                    .max(f32x4_extract_lane::<3>(mv));
                                let sc = mx / 4095.0;
                                *sc_dst.add(rs) = sc;
                                let inv = f32x4_splat(if sc > 0.0 { sc.recip() } else { 0.0 });
                                let dp = val_dst.add(rs * 64);
                                for j in (0..64).step_by(8) {
                                    let a = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(rp.add(j).cast()), inv)));
                                    let b = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(rp.add(j + 4).cast()), inv)));
                                    v128_store(dp.add(j).cast(), i16x8_narrow_i32x4(a, b));
                                }
                            }
                        }
                    }
                }
            }
            pack_fp16_to_fp32_4out(&s.weights, OFF_IN_HID_W, FF, IN_WIDTH, &mut s.fp32_4out_buf[FP32_IN_HID..FP32_IN_RES]);
            pack_fp16_to_fp32_4out(&s.weights, OFF_IN_RES_W, D, IN_WIDTH, &mut s.fp32_4out_buf[FP32_IN_RES..FP32_OUT_OUT]);
            pack_fp16_to_fp32_4out(&s.weights, OFF_OUT_OUT_W, OUT_WIDTH, FF, &mut s.fp32_4out_buf[FP32_OUT_OUT..FP32_OUT_RES]);
            pack_fp16_to_fp32_4out(&s.weights, OFF_OUT_RES_W, OUT_WIDTH, D, &mut s.fp32_4out_buf[FP32_OUT_RES..FP32_4OUT_TOTAL]);
        }
        s.ready = true;
        1
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn context_ptr() -> *mut f32 {
    with_state(|s| s.context.as_mut_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn future_cov_ptr() -> *mut f32 {
    with_state(|s| s.future_cov.as_mut_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn text_embeds_ptr() -> *mut f32 {
    with_state(|s| s.text_embeds.as_mut_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn text_counts_ptr() -> *mut u32 {
    with_state(|s| s.text_counts.as_mut_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn row_tags_ptr() -> *mut i32 {
    with_state(|s| s.row_tags.as_mut_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn scale_hints_ptr() -> *mut f32 {
    with_state(|s| s.scale_hints.as_mut_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn agg_mask_ptr() -> *mut u8 {
    with_state(|s| s.agg_mask.as_mut_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn handoff_ptr() -> *mut u8 {
    with_state(|s| s.handoff.as_mut_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn handoff_capacity() -> usize {
    HANDOFF_CAP
}

#[unsafe(no_mangle)]
pub extern "C" fn handoff_len() -> usize {
    with_state(|s| s.handoff_len)
}

#[unsafe(no_mangle)]
pub extern "C" fn result_ptr() -> *const f32 {
    with_state(|s| s.result.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn agg_result_ptr() -> *const f32 {
    with_state(|s| s.agg_result.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn set_quantile_range(lo: usize, hi: usize) {
    with_state(|s| {
        if lo <= MEDIAN_IDX && (MEDIAN_IDX..Q).contains(&hi) {
            s.q_lo = lo;
            s.q_hi = hi;
        } else {
            s.q_lo = 0;
            s.q_hi = Q - 1;
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn run_forecast(
    n_rows: usize,
    n_targets: usize,
    ctx_len: usize,
    horizon: usize,
    has_text: u32,
    has_agg: u32,
) -> i32 {
    #[cfg(not(any(feature = "c3-mini", feature = "c3-small-front", feature = "c3-small-1w")))]
    {
        let _ = (n_rows, n_targets, ctx_len, horizon, has_text, has_agg);
        0
    }
    #[cfg(feature = "c3-small-1w")]
    {
        with_state(|st| {
            if !st.ready {
                return 0;
            }
            let s = &mut *st;
            let (q_lo, q_hi) = if has_agg != 0 { (0, Q - 1) } else { (s.q_lo, s.q_hi) };
            s.q_lo = 0;
            s.q_hi = Q - 1;
            s.handoff_len = 0;
            let ok = small_1w::run_front_stage_1w(
                &s.weights,
                &s.plan,
                n_rows,
                n_targets,
                ctx_len,
                horizon,
                has_text != 0,
                &s.context,
                &s.future_cov,
                &s.text_embeds,
                &s.text_counts,
                &s.row_tags,
                &s.scale_hints,
                &mut s.meta,
                &mut s.scratch,
            );
            if !ok {
                return 0;
            }
            small_1w::run_encoder_layers_1w(&s.weights, &s.plan, &s.meta, &mut s.scratch);
            let agg_opt = if has_agg != 0 {
                Some((&s.agg_mask[..horizon], &mut s.handoff))
            } else {
                None
            };
            small_1w::run_back_stage_1w(&s.weights, &s.plan, &s.meta, &mut s.scratch, q_lo, q_hi, &mut s.result, agg_opt);
            if has_agg != 0 {
                s.handoff_len = s.handoff.len();
            }
            for r in 0..n_targets {
                let r_base = r * Q * horizon;
                for q in q_lo..=q_hi {
                    if !s.result[r_base + q * horizon..r_base + (q + 1) * horizon].iter().all(|v| v.is_finite()) {
                        return 0;
                    }
                }
            }
            1
        })
    }
    #[cfg(all(any(feature = "c3-mini", feature = "c3-small-front"), not(feature = "c3-small-1w")))]
    with_state(|st| {
        if !st.ready {
            return 0;
        }
        let s = &mut *st;
        #[cfg(feature = "c3-mini")]
        let (q_lo, q_hi) = (s.q_lo, s.q_hi);
        s.q_lo = 0;
        s.q_hi = Q - 1;
        let ok = run_front_stage(
            &s.weights,
            n_rows,
            n_targets,
            ctx_len,
            horizon,
            has_text != 0,
            has_agg != 0,
            &s.context,
            &s.future_cov,
            &s.text_embeds,
            &s.text_counts,
            &s.row_tags,
            &s.scale_hints,
            &s.agg_mask,
            &mut s.meta,
            &mut s.scratch,
            #[cfg(feature = "c3-mini")]
            &s.fp32_4out_buf,
            #[cfg(feature = "c3-mini")]
            &s.q8_sum_w,
        );
        if !ok {
            return 0;
        }
        #[cfg(feature = "c3-mini")]
        {
            run_encoder_layers(&s.weights, &s.meta, &mut s.scratch, &s.group_ov_vals, &s.group_ov_scales, &s.q8_sum_w);
            run_back_stage(&s.weights, &s.meta, &mut s.scratch, q_lo, q_hi, &mut s.result, &mut s.agg_result, &s.fp32_4out_buf, &s.q8_sum_w);
            let q_lo_eff = if has_agg != 0 { 0 } else { q_lo };
            let q_hi_eff = if has_agg != 0 { Q - 1 } else { q_hi };
            for r in 0..n_targets {
                let r_base = r * Q * horizon;
                for q in q_lo_eff..=q_hi_eff {
                    if !s.result[r_base + q * horizon..r_base + (q + 1) * horizon].iter().all(|v| v.is_finite()) {
                        return 0;
                    }
                }
            }
            1
        }
        #[cfg(all(feature = "c3-small-front", not(feature = "c3-mini")))]
        {
            run_encoder_layers(&s.weights, &s.meta, &mut s.scratch);
            s.handoff_len = serialize_handoff(&s.meta, &s.scratch.state, &mut s.handoff);
            i32::from(s.handoff_len > 0)
        }
    })
}

#[cfg(feature = "c3-mini")]
fn repeat_interleave4(src: &[f32], dst: &mut [f32]) {
    // SAFETY: `dst.len() >= src.len() * 4` guarantees every 4-lane write `dp.add(i * 4)` is in bounds.
    unsafe {
        let dp = dst.as_mut_ptr();
        for (i, &v) in src.iter().enumerate() {
            v128_store(dp.add(i * 4).cast(), f32x4_splat(v));
        }
    }
}

#[cfg(feature = "c3-mini")]
fn downsample4_rows_range(src: &[f32], dst: &mut [f32], q_lo: usize, q_hi: usize, horizon: usize) {
    let pass_h = horizon * 4;
    let quarter = f32x4_splat(0.25);
    for q in q_lo..=q_hi {
        // SAFETY: Release `assert!` verified `q_lo <= q_hi < Q`, `src.len() >= (q_hi + 1) * pass_h`, and `dst.len() >= (q_hi + 1) * horizon`.
        let sp = unsafe { src.as_ptr().add(q * pass_h) };
        // SAFETY: Release `assert!` verified `q_lo <= q_hi < Q`, `src.len() >= (q_hi + 1) * pass_h`, and `dst.len() >= (q_hi + 1) * horizon`.
        let dp = unsafe { dst.as_mut_ptr().add(q * horizon) };
        let mut t = 0;
        // SAFETY: Release `assert!` verified `q_lo <= q_hi < Q`, `src.len() >= (q_hi + 1) * pass_h`, and `dst.len() >= (q_hi + 1) * horizon`.
        unsafe {
            while t + 4 <= horizon {
                let s = sp.add(t * 4);
                let v0 = v128_load(s.cast());
                let v1 = v128_load(s.add(4).cast());
                let v2 = v128_load(s.add(8).cast());
                let v3 = v128_load(s.add(12).cast());
                let sums = hsum4_f32x4(v0, v1, v2, v3);
                v128_store(dp.add(t).cast(), f32x4_mul(sums, quarter));
                t += 4;
            }
            while t < horizon {
                let s = t * 4;
                *dp.add(t) = 0.25 * (*sp.add(s) + *sp.add(s + 1) + *sp.add(s + 2) + *sp.add(s + 3));
                t += 1;
            }
        }
    }
}

#[cfg(feature = "c3-mini")]
fn downsample4_inplace(buf: &mut [f32], n_targets: usize, q_lo: usize, q_hi: usize, horizon: usize) {
    let pass_h = horizon * 4;
    let quarter = f32x4_splat(0.25);
    let bp = buf.as_mut_ptr();
    for r_t in 0..n_targets {
        let r_pass = r_t * Q * pass_h;
        let r_dst = r_t * Q * horizon;
        for q in q_lo..=q_hi {
            // SAFETY: Release `assert!` verified `q_lo <= q_hi < Q` and `buf.len() >= n_targets * Q * pass_h`; reads (`r_pass + q * pass_h`) are always at or ahead of writes (`r_dst + q * horizon`).
            unsafe {
                let sp = bp.add(r_pass + q * pass_h);
                let dp = bp.add(r_dst + q * horizon);
                let mut t = 0;
                while t + 4 <= horizon {
                    let s = sp.add(t * 4);
                    let v0 = v128_load(s.cast());
                    let v1 = v128_load(s.add(4).cast());
                    let v2 = v128_load(s.add(8).cast());
                    let v3 = v128_load(s.add(12).cast());
                    let sums = hsum4_f32x4(v0, v1, v2, v3);
                    v128_store(dp.add(t).cast(), f32x4_mul(sums, quarter));
                    t += 4;
                }
                while t < horizon {
                    let s = t * 4;
                    *dp.add(t) = 0.25 * (*sp.add(s) + *sp.add(s + 1) + *sp.add(s + 2) + *sp.add(s + 3));
                    t += 1;
                }
            }
        }
    }
}

#[cfg(feature = "c3-mini")]
fn mirror_avg_target(
    pos: &[f32],
    neg: &[f32],
    dst: &mut [f32],
    q_lo: usize,
    q_hi: usize,
    horizon: usize,
    do_upsample: bool,
) {
    let pass_h = if do_upsample { horizon * 4 } else { horizon };
    let half = f32x4_splat(0.5);
    let eighth = f32x4_splat(0.125);
    for q in q_lo..=q_hi {
        let mq = Q - 1 - q;
        // SAFETY: Release `assert!` verified `q_lo <= q_hi < Q` and `pos`/`neg`/`dst` lengths cover all accessed rows.
        unsafe {
            let pp = pos.as_ptr().add(q * pass_h);
            let np = neg.as_ptr().add(mq * pass_h);
            let dp = dst.as_mut_ptr().add(q * horizon);
            let mut t = 0;
            if do_upsample {
                while t + 4 <= horizon {
                    let s = t * 4;
                    let d0 = f32x4_sub(v128_load(pp.add(s).cast()), v128_load(np.add(s).cast()));
                    let d1 = f32x4_sub(v128_load(pp.add(s + 4).cast()), v128_load(np.add(s + 4).cast()));
                    let d2 = f32x4_sub(v128_load(pp.add(s + 8).cast()), v128_load(np.add(s + 8).cast()));
                    let d3 = f32x4_sub(v128_load(pp.add(s + 12).cast()), v128_load(np.add(s + 12).cast()));
                    let sums = hsum4_f32x4(d0, d1, d2, d3);
                    v128_store(dp.add(t).cast(), f32x4_mul(sums, eighth));
                    t += 4;
                }
                while t < horizon {
                    let s = t * 4;
                    let sum = (*pp.add(s) - *np.add(s))
                        + (*pp.add(s + 1) - *np.add(s + 1))
                        + (*pp.add(s + 2) - *np.add(s + 2))
                        + (*pp.add(s + 3) - *np.add(s + 3));
                    *dp.add(t) = 0.125 * sum;
                    t += 1;
                }
            } else {
                while t + 4 <= horizon {
                    let pv = v128_load(pp.add(t).cast());
                    let nv = v128_load(np.add(t).cast());
                    v128_store(dp.add(t).cast(), f32x4_mul(f32x4_sub(pv, nv), half));
                    t += 4;
                }
                while t < horizon {
                    *dp.add(t) = 0.5 * (*pp.add(t) - *np.add(t));
                    t += 1;
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn run_forecast_accurate(
    n_rows: usize,
    n_targets: usize,
    ctx_len: usize,
    horizon: usize,
) -> i32 {
    #[cfg(not(feature = "c3-mini"))]
    {
        let _ = (n_rows, n_targets, ctx_len, horizon);
        0
    }
    #[cfg(feature = "c3-mini")]
    with_state(|st| {
        if !st.ready {
            return 0;
        }
        let s = &mut *st;
        let raw_lo = s.q_lo;
        let raw_hi = s.q_hi;
        s.q_lo = 0;
        s.q_hi = Q - 1;
        if !(1..=MAX_ROWS).contains(&n_rows)
            || !(1..=MAX_TARGETS).contains(&n_targets)
            || n_targets > n_rows
            || !(1..=MAX_CONTEXT).contains(&ctx_len)
            || !(1..=MAX_HORIZON).contains(&horizon)
            || n_targets * horizon > MAX_TARGET_HORIZON
        {
            return 0;
        }
        let q_lo = raw_lo.min(Q - 1 - raw_hi).min(MEDIAN_IDX);
        let q_hi = raw_hi.max(Q - 1 - raw_lo).max(MEDIAN_IDX);

        let mut floored = [false; MAX_TARGETS];
        for r in 0..n_targets {
            let row = &s.context[r * ctx_len..(r + 1) * ctx_len];
            let mut mn = f32::INFINITY;
            for &v in row {
                if v.is_finite() && v < mn {
                    mn = v;
                }
            }
            floored[r] = mn == 0.0;
        }

        let mut max_len = 0usize;
        for r in 0..n_rows {
            let row = &s.context[r * ctx_len..(r + 1) * ctx_len];
            if let Some(first_obs) = row.iter().position(|v| v.is_finite()) {
                let len = ctx_len - first_obs;
                if len > max_len {
                    max_len = len;
                }
            }
        }

        let keep = ctx_len.min(1024);
        let up_ctx = keep * 4;
        let up_hor = horizon * 4;
        let up_tokens = 4 + up_ctx.div_ceil(PATCH) + up_hor.div_ceil(PATCH);
        let do_upsample = (up_hor <= MAX_HORIZON)
            && (n_targets * up_hor <= MAX_TARGET_HORIZON)
            && (max_len > 0 && max_len <= 1024)
            && (up_tokens <= MAX_TOKENS)
            && (n_rows * up_tokens <= MAX_ROW_TOKENS)
            && (n_rows * up_ctx <= s.context.len())
            && (n_rows * up_hor <= s.future_cov.len());

        let (pass_ctx_len, pass_horizon) = if do_upsample {
            let src_start = ctx_len - keep;
            for r in 0..n_rows {
                let src = &s.context[r * ctx_len + src_start..(r + 1) * ctx_len];
                s.scratch.k[r * keep..(r + 1) * keep].copy_from_slice(src);
                let fut_src = &s.future_cov[r * horizon..(r + 1) * horizon];
                s.scratch.v[r * horizon..(r + 1) * horizon].copy_from_slice(fut_src);
            }
            repeat_interleave4(&s.scratch.k[..n_rows * keep], &mut s.context[..n_rows * up_ctx]);
            repeat_interleave4(&s.scratch.v[..n_rows * horizon], &mut s.future_cov[..n_rows * up_hor]);
            (up_ctx, up_hor)
        } else {
            (ctx_len, horizon)
        };

        let all_floored = floored[..n_targets].iter().all(|&f| f);
        if all_floored {
            let ok_pos = run_front_stage_inner(
                &s.weights,
                n_rows,
                n_targets,
                pass_ctx_len,
                pass_horizon,
                false,
                false,
                &s.context,
                &s.future_cov,
                &s.text_embeds,
                &s.text_counts,
                &s.row_tags,
                &s.scale_hints,
                &s.agg_mask,
                &mut s.meta,
                &mut s.scratch,
                None,
                do_upsample,
                &s.fp32_4out_buf,
                &s.q8_sum_w,
            );
            if !ok_pos {
                return 0;
            }
            run_encoder_layers(&s.weights, &s.meta, &mut s.scratch, &s.group_ov_vals, &s.group_ov_scales, &s.q8_sum_w);
            run_back_stage(&s.weights, &s.meta, &mut s.scratch, q_lo, q_hi, &mut s.result, &mut s.agg_result, &s.fp32_4out_buf, &s.q8_sum_w);
            if do_upsample {
                downsample4_inplace(&mut s.result, n_targets, q_lo, q_hi, horizon);
            }
            for r in 0..n_targets {
                let r_base = r * Q * horizon;
                for q in q_lo..=q_hi {
                    if !s.result[r_base + q * horizon..r_base + (q + 1) * horizon].iter().all(|v| v.is_finite()) {
                        return 0;
                    }
                }
            }
            return 1;
        }

        if !run_front_stage_tta_batched(
            &s.weights,
            n_rows,
            n_targets,
            pass_ctx_len,
            pass_horizon,
            &s.context,
            &s.future_cov,
            &mut s.meta,
            &mut s.scratch,
            do_upsample,
            &s.fp32_4out_buf,
            &s.q8_sum_w,
        ) {
            return 0;
        }
        run_encoder_layers_batched(&s.weights, &s.meta, &mut s.scratch, &s.group_ov_vals, &s.group_ov_scales, &s.q8_sum_w);
        i32::from(run_back_stage_tta_batched(
            &s.weights,
            &s.meta,
            &mut s.scratch,
            q_lo,
            q_hi,
            &floored,
            do_upsample,
            horizon,
            &mut s.result,
            &mut s.tta_pos_buf,
            &s.fp32_4out_buf,
            &s.q8_sum_w,
        ))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn run_back(handoff_bytes: usize) -> i32 {
    #[cfg(not(all(feature = "c3-small-back", not(feature = "c3-mini"), not(feature = "c3-small-front"))))]
    {
        let _ = handoff_bytes;
        0
    }
    #[cfg(all(feature = "c3-small-back", not(feature = "c3-mini"), not(feature = "c3-small-front")))]
    with_state(|st| {
        if !st.ready {
            return 0;
        }
        let s = &mut *st;
        if !deserialize_handoff(&s.handoff, handoff_bytes, &mut s.meta, &mut s.scratch.state) {
            return 0;
        }
        run_encoder_layers(&s.weights, &s.meta, &mut s.scratch);
        run_back_stage(&s.weights, &s.meta, &mut s.scratch, 0, Q - 1, &mut s.result, &mut s.agg_result);
        let n_out = s.meta.n_targets * Q * s.meta.horizon;
        i32::from(s.result[..n_out].iter().all(|v| v.is_finite()))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn run_agg(handoff_bytes: usize) -> i32 {
    #[cfg(not(feature = "c3-small-agg"))]
    {
        let _ = handoff_bytes;
        0
    }
    #[cfg(feature = "c3-small-agg")]
    with_state(|st| {
        if !st.ready || handoff_bytes > st.handoff.len() {
            return 0;
        }
        let s = &mut *st;
        i32::from(small_agg::run_agg_sidecar(
            &s.weights,
            &s.handoff[..handoff_bytes],
            &mut s.agg_scratch,
            &mut s.agg_result,
        ))
    })
}

#[cfg(feature = "c3-small-1w")]
#[path = "chronos3_small_1w.rs"]
mod small_1w;

#[cfg(feature = "c3-small-agg")]
#[path = "chronos3_small_agg.rs"]
mod small_agg;

#[cfg(test)]
#[path = "chronos3_tests.rs"]
mod tests;
