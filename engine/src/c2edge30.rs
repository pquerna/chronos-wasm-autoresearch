//! Specialized WebAssembly SIMD128 inference engine for univariate Amazon
//! Chronos-2 (120M, revision 29ec3766d36d6f73f0696f85560a422f50e8498c),
//! designed to run resident inside Cloudflare Workers' 128 MiB isolate limit.
//!
//! Static weight layout (88,732,816 bytes, compile-time offsets, zero parser):
//!   - 4 tiny I/O boundary matrices: FP32 (unpadded 48 input width, 2.95 MB)
//!   - 2 large I/O MLP matrices:     IEEE FP16 decoded on-the-fly in SIMD (9.44 MB)
//!   - 17 high-sensitivity encoder matrices (12× v, L0/L1/L11 wi, L11 ov/wo): Q8_G64 (15.33 MB)
//!   - Remaining 67 encoder matrices: Split-plane Q6_G64 + exact O@V diag split + wo-sorted FFN (60.82 MB)
//!   - All norms, biases, register, O@V diagonals: FP32 slices read zero-copy from &[u8] (0.19 MB)
//!   - 32-token micro-batched scratch + L2-tiled head-major 4-query SIMD attention (~6.50 MB)

use std::{arch::wasm32::*, cell::RefCell};

const D: usize = 768;
const FF: usize = 3072;
const LAYERS: usize = 12;
const HEADS: usize = 12;
const HEAD_DIM: usize = 64;
const PATCH: usize = 16;
const IN_WIDTH: usize = PATCH * 3; // 48
const Q: usize = 9;
const OUT_WIDTH: usize = Q * PATCH; // 144
const MAX_CONTEXT: usize = 8192;
const MAX_HORIZON: usize = 1024;
const MAX_TOKENS: usize = MAX_CONTEXT / PATCH + 1 + MAX_HORIZON / PATCH; // 577
const TILE: usize = 32;

// --- Exact compile-time byte layout matching model/pack.py --c2edge30 ---
const fn fp32_bytes(rows: usize, cols: usize) -> usize {
    rows * cols * 4
}
const fn fp16_bytes(rows: usize, cols: usize) -> usize {
    rows * cols * 2
}
const fn vec_bytes(len: usize) -> usize {
    len * 4
}
const fn q6_bytes(rows: usize, cols: usize) -> usize {
    assert!(cols % 64 == 0);
    rows * (cols / 64) * 50
}
const fn q8_bytes(rows: usize, cols: usize) -> usize {
    assert!(cols % 64 == 0);
    rows * (cols / 64) * 66
}

const fn layer_has_q8_ov(layer: usize) -> bool {
    layer == 11
}
const fn layer_has_q8_wi(layer: usize) -> bool {
    layer == 0 || layer == 1 || layer == 11
}
const fn layer_has_q8_wo(layer: usize) -> bool {
    layer == 11
}

const OFF_HEADER: usize = 0;
const OFF_IN_HID_W: usize = OFF_HEADER + 16;
const OFF_IN_HID_B: usize = OFF_IN_HID_W + fp32_bytes(FF, IN_WIDTH);
const OFF_IN_OUT_W: usize = OFF_IN_HID_B + vec_bytes(FF);
const OFF_IN_OUT_B: usize = OFF_IN_OUT_W + fp16_bytes(D, FF);
const OFF_IN_RES_W: usize = OFF_IN_OUT_B + vec_bytes(D);
const OFF_IN_RES_B: usize = OFF_IN_RES_W + fp32_bytes(D, IN_WIDTH);
const OFF_REG: usize = OFF_IN_RES_B + vec_bytes(D);
const OFF_LAYERS: usize = OFF_REG + vec_bytes(D);

// Fixed per-layer prefix relative offsets (identical up through L_GROUP_OV)
const L_TIME_NORM: usize = 0;
const L_Q: usize = L_TIME_NORM + vec_bytes(D);
const L_K: usize = L_Q + q6_bytes(D, D);
const L_V: usize = L_K + q6_bytes(D, D);
const L_O: usize = L_V + q8_bytes(D, D);
const L_GROUP_NORM: usize = L_O + q6_bytes(D, D);
const L_GROUP_OV_DIAG: usize = L_GROUP_NORM + vec_bytes(D);
const L_GROUP_OV: usize = L_GROUP_OV_DIAG + vec_bytes(D);

const fn l_ff_norm(layer: usize) -> usize {
    L_GROUP_OV + if layer_has_q8_ov(layer) { q8_bytes(D, D) } else { q6_bytes(D, D) }
}
const fn l_wi(layer: usize) -> usize {
    l_ff_norm(layer) + vec_bytes(D)
}
const fn l_wo(layer: usize) -> usize {
    l_wi(layer) + if layer_has_q8_wi(layer) { q8_bytes(FF, D) } else { q6_bytes(FF, D) }
}
const fn layer_bytes(layer: usize) -> usize {
    l_wo(layer) + if layer_has_q8_wo(layer) { q8_bytes(D, FF) } else { q6_bytes(D, FF) }
}

const fn compute_layer_offsets() -> [usize; LAYERS + 1] {
    let mut offs = [0usize; LAYERS + 1];
    offs[0] = OFF_LAYERS;
    let mut i = 0;
    while i < LAYERS {
        offs[i + 1] = offs[i] + layer_bytes(i);
        i += 1;
    }
    offs
}

const LAYER_OFFSETS: [usize; LAYERS + 1] = compute_layer_offsets();
const OFF_FINAL_NORM: usize = LAYER_OFFSETS[LAYERS];
const OFF_OUT_HID_W: usize = OFF_FINAL_NORM + vec_bytes(D);
const OFF_OUT_HID_B: usize = OFF_OUT_HID_W + fp16_bytes(FF, D);
const OFF_OUT_OUT_W: usize = OFF_OUT_HID_B + vec_bytes(FF);
const OFF_OUT_OUT_B: usize = OFF_OUT_OUT_W + fp32_bytes(OUT_WIDTH, FF);
const OFF_OUT_RES_W: usize = OFF_OUT_OUT_B + vec_bytes(OUT_WIDTH);
const OFF_OUT_RES_B: usize = OFF_OUT_RES_W + fp32_bytes(OUT_WIDTH, D);
pub const ARTIFACT_BYTES: usize = OFF_OUT_RES_B + vec_bytes(OUT_WIDTH);

const _: () = {
    assert!(ARTIFACT_BYTES == 88_732_816);
    assert!(layer_bytes(2) == 6_150_144);
    assert!(layer_bytes(0) == 6_739_968);
    assert!(layer_bytes(11) == 7_477_248);
};

// --- Low-level FP16 / FP32 & SIMD reduction helpers ---

#[inline(always)]
fn read_f32(w: &[u8], byte_off: usize) -> f32 {
    f32::from_le_bytes([
        w[byte_off],
        w[byte_off + 1],
        w[byte_off + 2],
        w[byte_off + 3],
    ])
}

#[cold]
#[inline(never)]
fn f16_subnormal_or_zero(bits: u16) -> f32 {
    let sign = (u32::from(bits) & 0x8000) << 16;
    let frac = u32::from(bits & 1023);
    let val = frac as f32 * (1.0 / 16_777_216.0);
    if sign == 0 { val } else { -val }
}

/// Fast predictable FP16 -> FP32 for finite non-NaN quantization group scales.
#[inline(always)]
fn f16_scale_to_f32(bits: u16) -> f32 {
    if (bits & 0x7c00) != 0 {
        let sign = (u32::from(bits) & 0x8000) << 16;
        let body = (u32::from(bits & 0x7fff) << 13) + 0x3800_0000;
        f32::from_bits(sign | body)
    } else {
        f16_subnormal_or_zero(bits)
    }
}

/// Branchless SIMD conversion of 4 IEEE-754 half-precision floats to f32x4.
#[inline(always)]
unsafe fn f16x4_load_to_f32x4(ptr: *const u8) -> v128 {
    unsafe {
        let raw = v128_load64_zero(ptr.cast());
        let h = u32x4_extend_low_u16x8(raw);
        let sign = u32x4_shl(v128_and(h, u32x4_splat(0x8000)), 16);
        let exp = v128_and(u32x4_shr(h, 10), u32x4_splat(31));
        let frac = v128_and(h, u32x4_splat(0x03ff));

        let norm_bits = v128_or(
            sign,
            v128_or(
                u32x4_shl(u32x4_add(exp, u32x4_splat(112)), 23),
                u32x4_shl(frac, 13),
            ),
        );
        let sub_mag = f32x4_mul(
            f32x4_convert_u32x4(frac),
            f32x4_splat(1.0 / 16_777_216.0),
        );
        let sub_bits = v128_or(sign, sub_mag);
        let is_zero_exp = u32x4_eq(exp, u32x4_splat(0));
        v128_bitselect(sub_bits, norm_bits, is_zero_exp)
    }
}

/// Pure-SIMD horizontal reduction of 4 i32x4 vectors into one i32x4:
/// returns [sum(s0), sum(s1), sum(s2), sum(s3)] with zero scalar lane extractions.
#[inline(always)]
unsafe fn hsum4_i32x4(s0: v128, s1: v128, s2: v128, s3: v128) -> v128 {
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
unsafe fn dot64_i16x8(
    w0: v128,
    w1: v128,
    w2: v128,
    w3: v128,
    w4: v128,
    w5: v128,
    w6: v128,
    w7: v128,
    p: *const i16,
) -> v128 {
    unsafe {
        let d0 = i32x4_dot_i16x8(w0, v128_load(p.cast()));
        let d1 = i32x4_dot_i16x8(w1, v128_load(p.add(8).cast()));
        let d2 = i32x4_dot_i16x8(w2, v128_load(p.add(16).cast()));
        let d3 = i32x4_dot_i16x8(w3, v128_load(p.add(24).cast()));
        let d4 = i32x4_dot_i16x8(w4, v128_load(p.add(32).cast()));
        let d5 = i32x4_dot_i16x8(w5, v128_load(p.add(40).cast()));
        let d6 = i32x4_dot_i16x8(w6, v128_load(p.add(48).cast()));
        let d7 = i32x4_dot_i16x8(w7, v128_load(p.add(56).cast()));
        i32x4_add(
            i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3)),
            i32x4_add(i32x4_add(d4, d5), i32x4_add(d6, d7)),
        )
    }
}

// --- Compile-time specialized Matrix Kernels ---

/// Direct FP32 SIMD matmul + bias for the 4 tiny boundary matrices (IN is a multiple of 16).
fn fp32_mat_bias<const IN: usize, const OUT: usize>(
    w: &[u8],
    w_off: usize,
    b_off: usize,
    x: &[f32],
    n: usize,
    y: &mut [f32],
) {
    const { assert!(IN % 16 == 0) };
    let row_bytes = IN * 4;
    let w_base = w[w_off..w_off + OUT * row_bytes].as_ptr();
    let b_base = w[b_off..b_off + OUT * 4].as_ptr();
    let mut token = 0;
    while token < n {
        let rem = n - token;
        let xp = x[token * IN..].as_ptr();
        let yp = &mut y[token * OUT..];
        if rem >= 4 {
            for r in 0..OUT {
                unsafe {
                    let wp = w_base.add(r * row_bytes);
                    let mut a0 = f32x4_splat(0.0);
                    let mut a1 = f32x4_splat(0.0);
                    let mut a2 = f32x4_splat(0.0);
                    let mut a3 = f32x4_splat(0.0);
                    for j in (0..IN).step_by(4) {
                        let wv = v128_load(wp.add(j * 4).cast());
                        a0 = f32x4_add(a0, f32x4_mul(wv, v128_load(xp.add(j).cast())));
                        a1 = f32x4_add(a1, f32x4_mul(wv, v128_load(xp.add(IN + j).cast())));
                        a2 = f32x4_add(a2, f32x4_mul(wv, v128_load(xp.add(2 * IN + j).cast())));
                        a3 = f32x4_add(a3, f32x4_mul(wv, v128_load(xp.add(3 * IN + j).cast())));
                    }
                    let bias = f32::from_le_bytes(*(b_base.add(r * 4) as *const [u8; 4]));
                    for (k, s) in [a0, a1, a2, a3].into_iter().enumerate() {
                        let dot = (f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s))
                            + (f32x4_extract_lane::<2>(s) + f32x4_extract_lane::<3>(s));
                        yp[k * OUT + r] = dot + bias;
                    }
                }
            }
            token += 4;
        } else {
            for t in 0..rem {
                let xpt = unsafe { xp.add(t * IN) };
                let out = &mut yp[t * OUT..(t + 1) * OUT];
                for r in 0..OUT {
                    unsafe {
                        let wp = w_base.add(r * row_bytes);
                        let mut a0 = f32x4_splat(0.0);
                        let mut a1 = f32x4_splat(0.0);
                        let mut a2 = f32x4_splat(0.0);
                        let mut a3 = f32x4_splat(0.0);
                        for j in (0..IN).step_by(16) {
                            a0 = f32x4_add(a0, f32x4_mul(v128_load(wp.add(j * 4).cast()), v128_load(xpt.add(j).cast())));
                            a1 = f32x4_add(a1, f32x4_mul(v128_load(wp.add((j + 4) * 4).cast()), v128_load(xpt.add(j + 4).cast())));
                            a2 = f32x4_add(a2, f32x4_mul(v128_load(wp.add((j + 8) * 4).cast()), v128_load(xpt.add(j + 8).cast())));
                            a3 = f32x4_add(a3, f32x4_mul(v128_load(wp.add((j + 12) * 4).cast()), v128_load(xpt.add(j + 12).cast())));
                        }
                        let s = f32x4_add(f32x4_add(a0, a1), f32x4_add(a2, a3));
                        let dot = (f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s))
                            + (f32x4_extract_lane::<2>(s) + f32x4_extract_lane::<3>(s));
                        let bias = f32::from_le_bytes(*(b_base.add(r * 4) as *const [u8; 4]));
                        out[r] = dot + bias;
                    }
                }
            }
            break;
        }
    }
}

/// On-the-fly FP16->FP32 SIMD matmul + bias for the 2 big I/O MLP matrices (0 RAM expansion).
fn fp16_mat_bias<const IN: usize, const OUT: usize>(
    w: &[u8],
    w_off: usize,
    b_off: usize,
    x: &[f32],
    n: usize,
    y: &mut [f32],
) {
    const { assert!(IN % 16 == 0) };
    let row_bytes = IN * 2;
    let w_slice = &w[w_off..w_off + OUT * row_bytes];
    let b_slice = &w[b_off..b_off + OUT * 4];
    let mut token = 0;
    while token < n {
        let rem = n - token;
        let xp = x[token * IN..].as_ptr();
        let yp = &mut y[token * OUT..];
        if rem >= 8 {
            fp16_tile::<IN, OUT, 8>(w_slice, b_slice, xp, yp);
            token += 8;
        } else if rem >= 4 {
            fp16_tile::<IN, OUT, 4>(w_slice, b_slice, xp, yp);
            token += 4;
        } else {
            match rem {
                1 => fp16_tile::<IN, OUT, 1>(w_slice, b_slice, xp, yp),
                2 => fp16_tile::<IN, OUT, 2>(w_slice, b_slice, xp, yp),
                _ => fp16_tile::<IN, OUT, 3>(w_slice, b_slice, xp, yp),
            }
            break;
        }
    }
}

fn fp16_tile<const IN: usize, const OUT: usize, const TOKENS: usize>(
    w_slice: &[u8],
    b_slice: &[u8],
    xp: *const f32,
    y: &mut [f32],
) {
    let row_bytes = IN * 2;
    let w_base = w_slice.as_ptr();
    let b_base = b_slice.as_ptr();
    for r in 0..OUT {
        unsafe {
            let wp = w_base.add(r * row_bytes);
            let mut acc = [f32x4_splat(0.0); TOKENS];
            for j in (0..IN).step_by(16) {
                let w0 = f16x4_load_to_f32x4(wp.add(j * 2));
                let w1 = f16x4_load_to_f32x4(wp.add((j + 4) * 2));
                let w2 = f16x4_load_to_f32x4(wp.add((j + 8) * 2));
                let w3 = f16x4_load_to_f32x4(wp.add((j + 12) * 2));
                for k in 0..TOKENS {
                    let row = xp.add(k * IN + j);
                    let p0 = f32x4_mul(w0, v128_load(row.cast()));
                    let p1 = f32x4_mul(w1, v128_load(row.add(4).cast()));
                    let p2 = f32x4_mul(w2, v128_load(row.add(8).cast()));
                    let p3 = f32x4_mul(w3, v128_load(row.add(12).cast()));
                    acc[k] = f32x4_add(acc[k], f32x4_add(f32x4_add(p0, p1), f32x4_add(p2, p3)));
                }
            }
            let bias = f32::from_le_bytes(*(b_base.add(r * 4) as *const [u8; 4]));
            for k in 0..TOKENS {
                let s = acc[k];
                let dot = (f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s))
                    + (f32x4_extract_lane::<2>(s) + f32x4_extract_lane::<3>(s));
                y[k * OUT + r] = dot + bias;
            }
        }
    }
}

/// Dynamic per-token i16 activation quantization to [-32767..+32767].
/// Safe for both Q6_G64 (max dot = 64*31*32767 = 65M) and Q8_G64 (max dot = 64*127*32767 = 266M << i32::MAX).
/// Computes per-4-token-quad non-zero bitmasks for sparse ReLU skipping on FFN wo.
struct QuantTile {
    vals: [i16; TILE * FF],
    scales: [f32; TILE],
    quad_masks: [u64; TILE / 4],
}

impl QuantTile {
    fn new() -> Self {
        Self {
            vals: [0; TILE * FF],
            scales: [0.0; TILE],
            quad_masks: [0; TILE / 4],
        }
    }

    fn prepare<const IN: usize, const SPARSE: bool>(&mut self, x: &[f32], n: usize) {
        const { assert!(IN % 64 == 0 && IN <= FF) };
        let ng = IN / 64;
        if SPARSE {
            self.quad_masks.fill(0);
        }
        for t in 0..n {
            let row = &x[t * IN..(t + 1) * IN];
            let dst = &mut self.vals[t * IN..(t + 1) * IN];
            let mut m0 = f32x4_splat(0.0);
            let mut m1 = f32x4_splat(0.0);
            let mut m2 = f32x4_splat(0.0);
            let mut m3 = f32x4_splat(0.0);
            unsafe {
                let rp = row.as_ptr();
                for j in (0..IN).step_by(16) {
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
            let scale = max_abs / 32767.0;
            self.scales[t] = scale;
            let inv = f32x4_splat(if scale > 0.0 { scale.recip() } else { 0.0 });
            let quad_idx = t / 4;
            let mut mask = if SPARSE { self.quad_masks[quad_idx] } else { 0 };
            unsafe {
                let rp = row.as_ptr();
                let dp = dst.as_mut_ptr();
                if SPARSE {
                    for g in 0..ng {
                        let base = g * 64;
                        let mut any = i16x8_splat(0);
                        for off in (0..64).step_by(8) {
                            let j = base + off;
                            let a = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(
                                v128_load(rp.add(j).cast()),
                                inv,
                            )));
                            let b = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(
                                v128_load(rp.add(j + 4).cast()),
                                inv,
                            )));
                            let q = i16x8_narrow_i32x4(a, b);
                            v128_store(dp.add(j).cast(), q);
                            any = v128_or(any, q);
                        }
                        if v128_any_true(any) {
                            mask |= 1u64 << g;
                        }
                    }
                    self.quad_masks[quad_idx] = mask;
                } else {
                    for j in (0..IN).step_by(8) {
                        let a = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(
                            v128_load(rp.add(j).cast()),
                            inv,
                        )));
                        let b = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(
                            v128_load(rp.add(j + 4).cast()),
                            inv,
                        )));
                        v128_store(dp.add(j).cast(), i16x8_narrow_i32x4(a, b));
                    }
                }
            }
        }
    }
}

/// Split-plane Q6_G64 matmul with 16-token SIMD tiling and zero-extract_lane 4x4 reductions.
fn q6_mat_prepared<const IN: usize, const OUT: usize, const SPARSE: bool>(
    w: &[u8],
    mat_off: usize,
    qt: &QuantTile,
    n: usize,
    y: &mut [f32],
) {
    const { assert!(IN % 64 == 0) };
    let ng = IN / 64;
    let scales_bytes = OUT * ng * 2;
    let low4_bytes = OUT * (IN / 2);
    let high2_bytes = OUT * (IN / 4);
    let s_base = w[mat_off..mat_off + scales_bytes].as_ptr();
    let l_base = w[mat_off + scales_bytes..mat_off + scales_bytes + low4_bytes].as_ptr();
    let h_base =
        w[mat_off + scales_bytes + low4_bytes..mat_off + scales_bytes + low4_bytes + high2_bytes]
            .as_ptr();

    let mut token = 0;
    while token < n {
        let rem = n - token;
        let xp = qt.vals[token * IN..].as_ptr();
        let x_scales = &qt.scales[token..];
        let yp = &mut y[token * OUT..];
        let qmasks = &qt.quad_masks[token / 4..];
        if rem >= 16 {
            q6_tile_quads::<IN, OUT, 4, SPARSE>(s_base, l_base, h_base, xp, x_scales, qmasks, yp);
            token += 16;
        } else if rem >= 8 {
            q6_tile_quads::<IN, OUT, 2, SPARSE>(s_base, l_base, h_base, xp, x_scales, qmasks, yp);
            token += 8;
        } else if rem >= 4 {
            q6_tile_quads::<IN, OUT, 1, SPARSE>(s_base, l_base, h_base, xp, x_scales, qmasks, yp);
            token += 4;
        } else {
            q6_tile_tail::<IN, OUT, SPARSE>(s_base, l_base, h_base, xp, x_scales, qmasks[0], rem, yp);
            break;
        }
    }
}

fn q6_tile_quads<const IN: usize, const OUT: usize, const QUADS: usize, const SPARSE: bool>(
    s_base: *const u8,
    l_base: *const u8,
    h_base: *const u8,
    xp: *const i16,
    x_scales: &[f32],
    qmasks: &[u64],
    y: &mut [f32],
) {
    let ng = IN / 64;
    let m0f = i8x16_splat(0x0f);
    let m30 = i8x16_splat(0x30);
    let bias = i8x16_splat(32);

    let mut union_mask = 0u64;
    let mut local_qmasks = [0u64; QUADS];
    if SPARSE {
        for qb in 0..QUADS {
            local_qmasks[qb] = qmasks[qb];
            union_mask |= qmasks[qb];
        }
        union_mask &= (1u64 << ng) - 1;
        if union_mask == 0 {
            y[..QUADS * 4 * OUT].fill(0.0);
            return;
        }
    }

    let mut xs_vecs = [f32x4_splat(0.0); QUADS];
    for qb in 0..QUADS {
        unsafe {
            xs_vecs[qb] = v128_load(x_scales.as_ptr().add(qb * 4).cast());
        }
    }

    for r in 0..OUT {
        let mut acc = [f32x4_splat(0.0); QUADS];
        unsafe {
            let rs_ptr = s_base.add(r * ng * 2);
            let rl_ptr = l_base.add(r * (IN / 2));
            let rh_ptr = h_base.add(r * (IN / 4));

            if !SPARSE {
                for g in 0..ng {
                    let sc_bits = u16::from_le_bytes(*(rs_ptr.add(g * 2) as *const [u8; 2]));
                    let w_scale_v = f32x4_splat(f16_scale_to_f32(sc_bits));

                    let lp = rl_ptr.add(g * 32);
                    let lo01 = v128_load(lp.cast());
                    let lo23 = v128_load(lp.add(16).cast());
                    let hi = v128_load(rh_ptr.add(g * 16).cast());

                    let q0 = i8x16_sub(v128_or(v128_and(lo01, m0f), v128_and(i8x16_shl(hi, 4), m30)), bias);
                    let q1 = i8x16_sub(v128_or(u8x16_shr(lo01, 4), v128_and(i8x16_shl(hi, 2), m30)), bias);
                    let q2 = i8x16_sub(v128_or(v128_and(lo23, m0f), v128_and(hi, m30)), bias);
                    let q3 = i8x16_sub(v128_or(u8x16_shr(lo23, 4), v128_and(u8x16_shr(hi, 2), m30)), bias);

                    let w0 = i16x8_extend_low_i8x16(q0);
                    let w1 = i16x8_extend_high_i8x16(q0);
                    let w2 = i16x8_extend_low_i8x16(q1);
                    let w3 = i16x8_extend_high_i8x16(q1);
                    let w4 = i16x8_extend_low_i8x16(q2);
                    let w5 = i16x8_extend_high_i8x16(q2);
                    let w6 = i16x8_extend_low_i8x16(q3);
                    let w7 = i16x8_extend_high_i8x16(q3);

                    let col_off = g * 64;
                    for qb in 0..QUADS {
                        let base_t = qb * 4;
                        let s0 = dot64_i16x8(w0, w1, w2, w3, w4, w5, w6, w7, xp.add(base_t * IN + col_off));
                        let s1 = dot64_i16x8(w0, w1, w2, w3, w4, w5, w6, w7, xp.add((base_t + 1) * IN + col_off));
                        let s2 = dot64_i16x8(w0, w1, w2, w3, w4, w5, w6, w7, xp.add((base_t + 2) * IN + col_off));
                        let s3 = dot64_i16x8(w0, w1, w2, w3, w4, w5, w6, w7, xp.add((base_t + 3) * IN + col_off));
                        let dots = hsum4_i32x4(s0, s1, s2, s3);
                        acc[qb] = f32x4_add(acc[qb], f32x4_mul(f32x4_convert_i32x4(dots), w_scale_v));
                    }
                }
            } else {
                let mut m = union_mask;
                while m != 0 {
                    let g = m.trailing_zeros() as usize;
                    let gbit = 1u64 << g;
                    m &= m - 1;

                    let sc_bits = u16::from_le_bytes(*(rs_ptr.add(g * 2) as *const [u8; 2]));
                    let w_scale_v = f32x4_splat(f16_scale_to_f32(sc_bits));

                    let lp = rl_ptr.add(g * 32);
                    let lo01 = v128_load(lp.cast());
                    let lo23 = v128_load(lp.add(16).cast());
                    let hi = v128_load(rh_ptr.add(g * 16).cast());

                    let q0 = i8x16_sub(v128_or(v128_and(lo01, m0f), v128_and(i8x16_shl(hi, 4), m30)), bias);
                    let q1 = i8x16_sub(v128_or(u8x16_shr(lo01, 4), v128_and(i8x16_shl(hi, 2), m30)), bias);
                    let q2 = i8x16_sub(v128_or(v128_and(lo23, m0f), v128_and(hi, m30)), bias);
                    let q3 = i8x16_sub(v128_or(u8x16_shr(lo23, 4), v128_and(u8x16_shr(hi, 2), m30)), bias);

                    let w0 = i16x8_extend_low_i8x16(q0);
                    let w1 = i16x8_extend_high_i8x16(q0);
                    let w2 = i16x8_extend_low_i8x16(q1);
                    let w3 = i16x8_extend_high_i8x16(q1);
                    let w4 = i16x8_extend_low_i8x16(q2);
                    let w5 = i16x8_extend_high_i8x16(q2);
                    let w6 = i16x8_extend_low_i8x16(q3);
                    let w7 = i16x8_extend_high_i8x16(q3);

                    let col_off = g * 64;
                    for qb in 0..QUADS {
                        if (local_qmasks[qb] & gbit) == 0 {
                            continue;
                        }
                        let base_t = qb * 4;
                        let s0 = dot64_i16x8(w0, w1, w2, w3, w4, w5, w6, w7, xp.add(base_t * IN + col_off));
                        let s1 = dot64_i16x8(w0, w1, w2, w3, w4, w5, w6, w7, xp.add((base_t + 1) * IN + col_off));
                        let s2 = dot64_i16x8(w0, w1, w2, w3, w4, w5, w6, w7, xp.add((base_t + 2) * IN + col_off));
                        let s3 = dot64_i16x8(w0, w1, w2, w3, w4, w5, w6, w7, xp.add((base_t + 3) * IN + col_off));
                        let dots = hsum4_i32x4(s0, s1, s2, s3);
                        acc[qb] = f32x4_add(acc[qb], f32x4_mul(f32x4_convert_i32x4(dots), w_scale_v));
                    }
                }
            }

            for qb in 0..QUADS {
                let scaled = f32x4_mul(acc[qb], xs_vecs[qb]);
                let base_t = qb * 4;
                y[base_t * OUT + r] = f32x4_extract_lane::<0>(scaled);
                y[(base_t + 1) * OUT + r] = f32x4_extract_lane::<1>(scaled);
                y[(base_t + 2) * OUT + r] = f32x4_extract_lane::<2>(scaled);
                y[(base_t + 3) * OUT + r] = f32x4_extract_lane::<3>(scaled);
            }
        }
    }
}

fn q6_tile_tail<const IN: usize, const OUT: usize, const SPARSE: bool>(
    s_base: *const u8,
    l_base: *const u8,
    h_base: *const u8,
    xp: *const i16,
    x_scales: &[f32],
    mask: u64,
    rem: usize,
    y: &mut [f32],
) {
    let ng = IN / 64;
    let m0f = i8x16_splat(0x0f);
    let m30 = i8x16_splat(0x30);
    let bias = i8x16_splat(32);
    let active = if SPARSE { mask & ((1u64 << ng) - 1) } else { (1u64 << ng) - 1 };
    if active == 0 {
        y[..rem * OUT].fill(0.0);
        return;
    }

    for r in 0..OUT {
        let mut acc = [0.0f32; 3];
        unsafe {
            let rs_ptr = s_base.add(r * ng * 2);
            let rl_ptr = l_base.add(r * (IN / 2));
            let rh_ptr = h_base.add(r * (IN / 4));
            let mut m = active;
            while m != 0 {
                let g = m.trailing_zeros() as usize;
                m &= m - 1;
                let sc_bits = u16::from_le_bytes(*(rs_ptr.add(g * 2) as *const [u8; 2]));
                let w_scale = f16_scale_to_f32(sc_bits);

                let lp = rl_ptr.add(g * 32);
                let lo01 = v128_load(lp.cast());
                let lo23 = v128_load(lp.add(16).cast());
                let hi = v128_load(rh_ptr.add(g * 16).cast());

                let q0 = i8x16_sub(v128_or(v128_and(lo01, m0f), v128_and(i8x16_shl(hi, 4), m30)), bias);
                let q1 = i8x16_sub(v128_or(u8x16_shr(lo01, 4), v128_and(i8x16_shl(hi, 2), m30)), bias);
                let q2 = i8x16_sub(v128_or(v128_and(lo23, m0f), v128_and(hi, m30)), bias);
                let q3 = i8x16_sub(v128_or(u8x16_shr(lo23, 4), v128_and(u8x16_shr(hi, 2), m30)), bias);

                let w0 = i16x8_extend_low_i8x16(q0);
                let w1 = i16x8_extend_high_i8x16(q0);
                let w2 = i16x8_extend_low_i8x16(q1);
                let w3 = i16x8_extend_high_i8x16(q1);
                let w4 = i16x8_extend_low_i8x16(q2);
                let w5 = i16x8_extend_high_i8x16(q2);
                let w6 = i16x8_extend_low_i8x16(q3);
                let w7 = i16x8_extend_high_i8x16(q3);

                let col_off = g * 64;
                for k in 0..rem {
                    let sum = dot64_i16x8(w0, w1, w2, w3, w4, w5, w6, w7, xp.add(k * IN + col_off));
                    let dot = (i32x4_extract_lane::<0>(sum) + i32x4_extract_lane::<1>(sum))
                        + (i32x4_extract_lane::<2>(sum) + i32x4_extract_lane::<3>(sum));
                    acc[k] += (dot as f32) * w_scale;
                }
            }
            for k in 0..rem {
                y[k * OUT + r] = acc[k] * x_scales[k];
            }
        }
    }
}

/// Direct signed 8-bit group-64 matmul (Q8_G64) for all 12 v projections + L0,1,11 wi.
/// Zero bit-unpacking: 4 v128 loads of i8x16 -> i16x8 -> i32x4_dot_i16x8 + hsum4_i32x4.
fn q8_mat_prepared<const IN: usize, const OUT: usize>(
    w: &[u8],
    mat_off: usize,
    qt: &QuantTile,
    n: usize,
    y: &mut [f32],
) {
    const { assert!(IN % 64 == 0) };
    let ng = IN / 64;
    let scales_bytes = OUT * ng * 2;
    let q_bytes = OUT * IN;
    let s_base = w[mat_off..mat_off + scales_bytes].as_ptr();
    let q_base = w[mat_off + scales_bytes..mat_off + scales_bytes + q_bytes].as_ptr();

    let mut token = 0;
    while token < n {
        let rem = n - token;
        let xp = qt.vals[token * IN..].as_ptr();
        let x_scales = &qt.scales[token..];
        let yp = &mut y[token * OUT..];
        if rem >= 16 {
            q8_tile_quads::<IN, OUT, 4>(s_base, q_base, xp, x_scales, yp);
            token += 16;
        } else if rem >= 8 {
            q8_tile_quads::<IN, OUT, 2>(s_base, q_base, xp, x_scales, yp);
            token += 8;
        } else if rem >= 4 {
            q8_tile_quads::<IN, OUT, 1>(s_base, q_base, xp, x_scales, yp);
            token += 4;
        } else {
            q8_tile_tail::<IN, OUT>(s_base, q_base, xp, x_scales, rem, yp);
            break;
        }
    }
}

fn q8_tile_quads<const IN: usize, const OUT: usize, const QUADS: usize>(
    s_base: *const u8,
    q_base: *const u8,
    xp: *const i16,
    x_scales: &[f32],
    y: &mut [f32],
) {
    let ng = IN / 64;
    let mut xs_vecs = [f32x4_splat(0.0); QUADS];
    for qb in 0..QUADS {
        unsafe {
            xs_vecs[qb] = v128_load(x_scales.as_ptr().add(qb * 4).cast());
        }
    }

    for r in 0..OUT {
        let mut acc = [f32x4_splat(0.0); QUADS];
        unsafe {
            let rs_ptr = s_base.add(r * ng * 2);
            let rq_ptr = q_base.add(r * IN);
            for g in 0..ng {
                let sc_bits = u16::from_le_bytes(*(rs_ptr.add(g * 2) as *const [u8; 2]));
                let w_scale_v = f32x4_splat(f16_scale_to_f32(sc_bits));

                let col_off = g * 64;
                let qp = rq_ptr.add(col_off);
                let q0 = v128_load(qp.cast());
                let q1 = v128_load(qp.add(16).cast());
                let q2 = v128_load(qp.add(32).cast());
                let q3 = v128_load(qp.add(48).cast());

                let w0 = i16x8_extend_low_i8x16(q0);
                let w1 = i16x8_extend_high_i8x16(q0);
                let w2 = i16x8_extend_low_i8x16(q1);
                let w3 = i16x8_extend_high_i8x16(q1);
                let w4 = i16x8_extend_low_i8x16(q2);
                let w5 = i16x8_extend_high_i8x16(q2);
                let w6 = i16x8_extend_low_i8x16(q3);
                let w7 = i16x8_extend_high_i8x16(q3);

                for qb in 0..QUADS {
                    let base_t = qb * 4;
                    let s0 = dot64_i16x8(w0, w1, w2, w3, w4, w5, w6, w7, xp.add(base_t * IN + col_off));
                    let s1 = dot64_i16x8(w0, w1, w2, w3, w4, w5, w6, w7, xp.add((base_t + 1) * IN + col_off));
                    let s2 = dot64_i16x8(w0, w1, w2, w3, w4, w5, w6, w7, xp.add((base_t + 2) * IN + col_off));
                    let s3 = dot64_i16x8(w0, w1, w2, w3, w4, w5, w6, w7, xp.add((base_t + 3) * IN + col_off));
                    let dots = hsum4_i32x4(s0, s1, s2, s3);
                    acc[qb] = f32x4_add(acc[qb], f32x4_mul(f32x4_convert_i32x4(dots), w_scale_v));
                }
            }
            for qb in 0..QUADS {
                let scaled = f32x4_mul(acc[qb], xs_vecs[qb]);
                let base_t = qb * 4;
                y[base_t * OUT + r] = f32x4_extract_lane::<0>(scaled);
                y[(base_t + 1) * OUT + r] = f32x4_extract_lane::<1>(scaled);
                y[(base_t + 2) * OUT + r] = f32x4_extract_lane::<2>(scaled);
                y[(base_t + 3) * OUT + r] = f32x4_extract_lane::<3>(scaled);
            }
        }
    }
}

fn q8_tile_tail<const IN: usize, const OUT: usize>(
    s_base: *const u8,
    q_base: *const u8,
    xp: *const i16,
    x_scales: &[f32],
    rem: usize,
    y: &mut [f32],
) {
    let ng = IN / 64;
    for r in 0..OUT {
        let mut acc = [0.0f32; 3];
        unsafe {
            let rs_ptr = s_base.add(r * ng * 2);
            let rq_ptr = q_base.add(r * IN);
            for g in 0..ng {
                let sc_bits = u16::from_le_bytes(*(rs_ptr.add(g * 2) as *const [u8; 2]));
                let w_scale = f16_scale_to_f32(sc_bits);

                let col_off = g * 64;
                let qp = rq_ptr.add(col_off);
                let q0 = v128_load(qp.cast());
                let q1 = v128_load(qp.add(16).cast());
                let q2 = v128_load(qp.add(32).cast());
                let q3 = v128_load(qp.add(48).cast());

                let w0 = i16x8_extend_low_i8x16(q0);
                let w1 = i16x8_extend_high_i8x16(q0);
                let w2 = i16x8_extend_low_i8x16(q1);
                let w3 = i16x8_extend_high_i8x16(q1);
                let w4 = i16x8_extend_low_i8x16(q2);
                let w5 = i16x8_extend_high_i8x16(q2);
                let w6 = i16x8_extend_low_i8x16(q3);
                let w7 = i16x8_extend_high_i8x16(q3);

                for k in 0..rem {
                    let sum = dot64_i16x8(w0, w1, w2, w3, w4, w5, w6, w7, xp.add(k * IN + col_off));
                    let dot = (i32x4_extract_lane::<0>(sum) + i32x4_extract_lane::<1>(sum))
                        + (i32x4_extract_lane::<2>(sum) + i32x4_extract_lane::<3>(sum));
                    acc[k] += (dot as f32) * w_scale;
                }
            }
            for k in 0..rem {
                y[k * OUT + r] = acc[k] * x_scales[k];
            }
        }
    }
}

// --- Elementwise, Norm, RoPE & L2-Tiled Head-Major SIMD Attention ---

#[inline(always)]
fn add_inplace(dst: &mut [f32], src: &[f32]) {
    let n = dst.len();
    let mut i = 0;
    unsafe {
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        while i + 4 <= n {
            v128_store(
                dp.add(i).cast(),
                f32x4_add(v128_load(dp.add(i).cast()), v128_load(sp.add(i).cast())),
            );
            i += 4;
        }
    }
    while i < n {
        dst[i] += src[i];
        i += 1;
    }
}

/// Fused residual update for diagonal-split O@V:
/// state[t, j] += off_out[t, j] + normed[t, j] * diag[j]
#[inline(always)]
fn add_ov_diag_residual(state: &mut [f32], off_out: &[f32], normed: &[f32], w: &[u8], diag_off: usize, cnt: usize) {
    let dp_diag = w[diag_off..diag_off + D * 4].as_ptr();
    for t in 0..cnt {
        unsafe {
            let st = state.as_mut_ptr().add(t * D);
            let oo = off_out.as_ptr().add(t * D);
            let nm = normed.as_ptr().add(t * D);
            for j in (0..D).step_by(4) {
                let s = v128_load(st.add(j).cast());
                let o = v128_load(oo.add(j).cast());
                let x = v128_load(nm.add(j).cast());
                let d = v128_load(dp_diag.add(j * 4).cast());
                v128_store(st.add(j).cast(), f32x4_add(s, f32x4_add(o, f32x4_mul(x, d))));
            }
        }
    }
}

#[inline(always)]
fn relu_inplace(x: &mut [f32]) {
    let n = x.len();
    let zero = f32x4_splat(0.0);
    let mut i = 0;
    unsafe {
        let p = x.as_mut_ptr();
        while i + 4 <= n {
            v128_store(p.add(i).cast(), f32x4_max(v128_load(p.add(i).cast()), zero));
            i += 4;
        }
    }
    while i < n {
        x[i] = x[i].max(0.0);
        i += 1;
    }
}

fn rms_norm(x: &[f32], w_bytes: &[u8], norm_off: usize, n: usize, y: &mut [f32]) {
    let gp = w_bytes[norm_off..norm_off + D * 4].as_ptr();
    for t in 0..n {
        let src = &x[t * D..(t + 1) * D];
        let dst = &mut y[t * D..(t + 1) * D];
        unsafe {
            let sp = src.as_ptr();
            let mut a0 = f32x4_splat(0.0);
            let mut a1 = f32x4_splat(0.0);
            let mut a2 = f32x4_splat(0.0);
            let mut a3 = f32x4_splat(0.0);
            for j in (0..D).step_by(16) {
                let v0 = v128_load(sp.add(j).cast());
                let v1 = v128_load(sp.add(j + 4).cast());
                let v2 = v128_load(sp.add(j + 8).cast());
                let v3 = v128_load(sp.add(j + 12).cast());
                a0 = f32x4_add(a0, f32x4_mul(v0, v0));
                a1 = f32x4_add(a1, f32x4_mul(v1, v1));
                a2 = f32x4_add(a2, f32x4_mul(v2, v2));
                a3 = f32x4_add(a3, f32x4_mul(v3, v3));
            }
            let s = f32x4_add(f32x4_add(a0, a1), f32x4_add(a2, a3));
            let ss = (f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s))
                + (f32x4_extract_lane::<2>(s) + f32x4_extract_lane::<3>(s));
            let inv = f32x4_splat((ss / D as f32 + 1e-6).sqrt().recip());
            let dp = dst.as_mut_ptr();
            for j in (0..D).step_by(4) {
                let v = v128_load(sp.add(j).cast());
                let g = v128_load(gp.add(j * 4).cast());
                v128_store(dp.add(j).cast(), f32x4_mul(f32x4_mul(v, inv), g));
            }
        }
    }
}

/// Fast SIMD exp(x) for x <= 0 (softmax): max rel error < 3e-7 on [-88, 0].
#[inline(always)]
unsafe fn fast_exp_neg_x4(x: v128) -> v128 {
    let clamped = f32x4_max(x, f32x4_splat(-87.33654));
    let log2e = f32x4_splat(1.442_695_040_888_963_4);
    let n_f = f32x4_nearest(f32x4_mul(clamped, log2e));
    let r = f32x4_sub(
        f32x4_sub(clamped, f32x4_mul(n_f, f32x4_splat(0.693_359_375))),
        f32x4_mul(n_f, f32x4_splat(-2.121_944_4e-4)),
    );
    let mut p = f32x4_splat(1.987_569_1e-4);
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.398_199_95e-3));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(8.333_452e-3));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(4.166_579_6e-2));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.666_666_6e-1));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(5.0e-1));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.0));
    let ni = i32x4_trunc_sat_f32x4(n_f);
    let pow2 = i32x4_shl(i32x4_add(ni, i32x4_splat(127)), 23);
    let res = f32x4_mul(p, pow2);
    v128_and(res, f32x4_gt(x, f32x4_splat(-87.33654)))
}

#[inline(always)]
fn dot_head64(a: *const f32, b: *const f32) -> f32 {
    unsafe {
        let mut s0 = f32x4_splat(0.0);
        let mut s1 = f32x4_splat(0.0);
        let mut s2 = f32x4_splat(0.0);
        let mut s3 = f32x4_splat(0.0);
        for j in (0..HEAD_DIM).step_by(16) {
            s0 = f32x4_add(s0, f32x4_mul(v128_load(a.add(j).cast()), v128_load(b.add(j).cast())));
            s1 = f32x4_add(s1, f32x4_mul(v128_load(a.add(j + 4).cast()), v128_load(b.add(j + 4).cast())));
            s2 = f32x4_add(s2, f32x4_mul(v128_load(a.add(j + 8).cast()), v128_load(b.add(j + 8).cast())));
            s3 = f32x4_add(s3, f32x4_mul(v128_load(a.add(j + 12).cast()), v128_load(b.add(j + 12).cast())));
        }
        let s = f32x4_add(f32x4_add(s0, s1), f32x4_add(s2, s3));
        (f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s))
            + (f32x4_extract_lane::<2>(s) + f32x4_extract_lane::<3>(s))
    }
}

/// 4-query dot product against a single 64-float key vector (4x less K bandwidth!).
#[inline(always)]
unsafe fn dot4_head64(
    q0: *const f32,
    q1: *const f32,
    q2: *const f32,
    q3: *const f32,
    kp: *const f32,
) -> (f32, f32, f32, f32) {
    unsafe {
        let mut a0 = f32x4_splat(0.0);
        let mut a1 = f32x4_splat(0.0);
        let mut a2 = f32x4_splat(0.0);
        let mut a3 = f32x4_splat(0.0);
        for j in (0..HEAD_DIM).step_by(4) {
            let kv = v128_load(kp.add(j).cast());
            a0 = f32x4_add(a0, f32x4_mul(v128_load(q0.add(j).cast()), kv));
            a1 = f32x4_add(a1, f32x4_mul(v128_load(q1.add(j).cast()), kv));
            a2 = f32x4_add(a2, f32x4_mul(v128_load(q2.add(j).cast()), kv));
            a3 = f32x4_add(a3, f32x4_mul(v128_load(q3.add(j).cast()), kv));
        }
        let t01 = f32x4_add(
            i32x4_shuffle::<0, 2, 4, 6>(a0, a1),
            i32x4_shuffle::<1, 3, 5, 7>(a0, a1),
        );
        let t23 = f32x4_add(
            i32x4_shuffle::<0, 2, 4, 6>(a2, a3),
            i32x4_shuffle::<1, 3, 5, 7>(a2, a3),
        );
        let res = f32x4_add(
            i32x4_shuffle::<0, 2, 4, 6>(t01, t23),
            i32x4_shuffle::<1, 3, 5, 7>(t01, t23),
        );
        (
            f32x4_extract_lane::<0>(res),
            f32x4_extract_lane::<1>(res),
            f32x4_extract_lane::<2>(res),
            f32x4_extract_lane::<3>(res),
        )
    }
}

/// Zero-spill softmax + V accumulation for one query against n_active compact keys.
/// Splits 64-float head into two 32-float halves (8 XMM accumulators each -> zero register spills).
#[inline(always)]
fn softmax_and_accum_v(scores: &mut [f32], max_s: f32, n_active: usize, v_base: *const f32, dst: *mut f32) {
    let vmax = f32x4_splat(max_s);
    let mut sum_v = f32x4_splat(0.0);
    let n4 = n_active & !3;
    unsafe {
        let sp = scores.as_mut_ptr();
        for k in (0..n4).step_by(4) {
            let s = f32x4_sub(v128_load(sp.add(k).cast()), vmax);
            let e = fast_exp_neg_x4(s);
            v128_store(sp.add(k).cast(), e);
            sum_v = f32x4_add(sum_v, e);
        }
    }
    let mut sum = (f32x4_extract_lane::<0>(sum_v) + f32x4_extract_lane::<1>(sum_v))
        + (f32x4_extract_lane::<2>(sum_v) + f32x4_extract_lane::<3>(sum_v));
    for k in n4..n_active {
        let e = (scores[k] - max_s).exp();
        scores[k] = e;
        sum += e;
    }
    let inv = sum.recip();

    // Two 8-register halves (0..32 and 32..64) over L1-resident 64-key blocks -> zero spills!
    let mut lo = [f32x4_splat(0.0); 8];
    let mut hi = [f32x4_splat(0.0); 8];
    unsafe {
        let mut k0 = 0;
        while k0 < n_active {
            let k1 = (k0 + 64).min(n_active);
            for k in k0..k1 {
                let prob = scores[k] * inv;
                if prob == 0.0 {
                    continue;
                }
                let p_vec = f32x4_splat(prob);
                let vk = v_base.add(k * HEAD_DIM);
                lo[0] = f32x4_add(lo[0], f32x4_mul(p_vec, v128_load(vk.cast())));
                lo[1] = f32x4_add(lo[1], f32x4_mul(p_vec, v128_load(vk.add(4).cast())));
                lo[2] = f32x4_add(lo[2], f32x4_mul(p_vec, v128_load(vk.add(8).cast())));
                lo[3] = f32x4_add(lo[3], f32x4_mul(p_vec, v128_load(vk.add(12).cast())));
                lo[4] = f32x4_add(lo[4], f32x4_mul(p_vec, v128_load(vk.add(16).cast())));
                lo[5] = f32x4_add(lo[5], f32x4_mul(p_vec, v128_load(vk.add(20).cast())));
                lo[6] = f32x4_add(lo[6], f32x4_mul(p_vec, v128_load(vk.add(24).cast())));
                lo[7] = f32x4_add(lo[7], f32x4_mul(p_vec, v128_load(vk.add(28).cast())));
            }
            for k in k0..k1 {
                let prob = scores[k] * inv;
                if prob == 0.0 {
                    continue;
                }
                let p_vec = f32x4_splat(prob);
                let vk = v_base.add(k * HEAD_DIM + 32);
                hi[0] = f32x4_add(hi[0], f32x4_mul(p_vec, v128_load(vk.cast())));
                hi[1] = f32x4_add(hi[1], f32x4_mul(p_vec, v128_load(vk.add(4).cast())));
                hi[2] = f32x4_add(hi[2], f32x4_mul(p_vec, v128_load(vk.add(8).cast())));
                hi[3] = f32x4_add(hi[3], f32x4_mul(p_vec, v128_load(vk.add(12).cast())));
                hi[4] = f32x4_add(hi[4], f32x4_mul(p_vec, v128_load(vk.add(16).cast())));
                hi[5] = f32x4_add(hi[5], f32x4_mul(p_vec, v128_load(vk.add(20).cast())));
                hi[6] = f32x4_add(hi[6], f32x4_mul(p_vec, v128_load(vk.add(24).cast())));
                hi[7] = f32x4_add(hi[7], f32x4_mul(p_vec, v128_load(vk.add(28).cast())));
            }
            k0 = k1;
        }
        for i in 0..8 {
            v128_store(dst.add(i * 4).cast(), lo[i]);
        }
        for i in 0..8 {
            v128_store(dst.add(32 + i * 4).cast(), hi[i]);
        }
    }
}

/// Rotate one 64-element head slice in-place using precomputed (sin, cos) pairs.
#[inline(always)]
fn rotate_head(head: &mut [f32], angles: &[(f32, f32)]) {
    let (a, b) = head.split_at_mut(HEAD_DIM / 2);
    for i in 0..(HEAD_DIM / 2) {
        let (s, c) = angles[i];
        let (x, y) = (a[i], b[i]);
        a[i] = x * c - y * s;
        b[i] = y * c + x * s;
    }
}

// --- Preallocated Tiled Arena (~6.5 MB total for 8,192 context / 1,024 horizon) ---

struct Arena {
    state: Vec<f32>,   // MAX_TOKENS * D = 1.77 MB
    k_heads: Vec<f32>, // HEADS * MAX_TOKENS * HEAD_DIM = 1.77 MB (compacted to active keys!)
    v_heads: Vec<f32>, // HEADS * MAX_TOKENS * HEAD_DIM = 1.77 MB (compacted to active keys!)
    rope: Vec<(f32, f32)>,
    tile_x: [f32; TILE * D],
    tile_tmp: [f32; TILE * D],
    tile_ff: [f32; TILE * FF], // also reused as tile_q[..TILE*D] during attention!
    tile_patches: [f32; TILE * IN_WIDTH],
    tile_out: [f32; TILE * OUT_WIDTH],
    quant: QuantTile,
    key_mask: [bool; MAX_TOKENS],
    scores0: [f32; MAX_TOKENS + 4],
    scores1: [f32; MAX_TOKENS + 4],
    scores2: [f32; MAX_TOKENS + 4],
    scores3: [f32; MAX_TOKENS + 4],
}

impl Arena {
    fn new() -> Box<Self> {
        let rope = (0..MAX_TOKENS)
            .flat_map(|pos| {
                (0..HEAD_DIM / 2).map(move |d| {
                    ((pos as f32) / 10000.0f32.powf(d as f32 / (HEAD_DIM / 2) as f32)).sin_cos()
                })
            })
            .collect();
        Box::new(Self {
            state: vec![0.0; MAX_TOKENS * D],
            k_heads: vec![0.0; HEADS * MAX_TOKENS * HEAD_DIM],
            v_heads: vec![0.0; HEADS * MAX_TOKENS * HEAD_DIM],
            rope,
            tile_x: [0.0; TILE * D],
            tile_tmp: [0.0; TILE * D],
            tile_ff: [0.0; TILE * FF],
            tile_patches: [0.0; TILE * IN_WIDTH],
            tile_out: [0.0; TILE * OUT_WIDTH],
            quant: QuantTile::new(),
            key_mask: [true; MAX_TOKENS],
            scores0: [0.0; MAX_TOKENS + 4],
            scores1: [0.0; MAX_TOKENS + 4],
            scores2: [0.0; MAX_TOKENS + 4],
            scores3: [0.0; MAX_TOKENS + 4],
        })
    }
}

fn validate_artifact(w: &[u8]) -> bool {
    if w.len() != ARTIFACT_BYTES {
        return false;
    }
    if &w[0..8] != b"C2EDGE30" {
        return false;
    }
    let ver = u32::from_le_bytes([w[8], w[9], w[10], w[11]]);
    let flags = u32::from_le_bytes([w[12], w[13], w[14], w[15]]);
    if ver != 2 || flags != 0 {
        return false;
    }
    let check_f32 = |off: usize, count: usize| -> bool {
        (0..count).all(|i| read_f32(w, off + i * 4).is_finite())
    };
    if !check_f32(OFF_IN_HID_W, FF * IN_WIDTH + FF)
        || !check_f32(OFF_IN_OUT_B, D)
        || !check_f32(OFF_IN_RES_W, D * IN_WIDTH + D)
        || !check_f32(OFF_REG, D)
        || !check_f32(OFF_FINAL_NORM, D)
        || !check_f32(OFF_OUT_HID_B, FF)
        || !check_f32(OFF_OUT_OUT_W, OUT_WIDTH * FF + OUT_WIDTH)
        || !check_f32(OFF_OUT_RES_W, OUT_WIDTH * D + OUT_WIDTH)
    {
        return false;
    }
    for i in 0..LAYERS {
        let base = LAYER_OFFSETS[i];
        if !check_f32(base + L_TIME_NORM, D)
            || !check_f32(base + L_GROUP_NORM, D)
            || !check_f32(base + L_GROUP_OV_DIAG, D)
            || !check_f32(base + l_ff_norm(i), D)
        {
            return false;
        }
    }
    true
}

fn run_forecast(w: &[u8], history: &[f32], horizon: usize, result: &mut [f64], a: &mut Arena) {
    let c = history.len().div_ceil(PATCH);
    let f = horizon.div_ceil(PATCH);
    let n = c + 1 + f;

    // 1. Upstream-exact finite-observation InstanceNorm statistics
    let mut observed = 0usize;
    let mut sum = 0.0f64;
    for &x in history {
        if x.is_finite() {
            sum += f64::from(x);
            observed += 1;
        }
    }
    let loc = if observed > 0 { sum / observed as f64 } else { 0.0 };
    let var = if observed > 0 {
        let mut ss = 0.0f64;
        for &x in history {
            if x.is_finite() {
                let d = f64::from(x) - loc;
                ss += d * d;
            }
        }
        ss / observed as f64
    } else {
        1.0
    };
    let scale = match var as f32 {
        0.0 => 1e-5,
        x if x.is_infinite() => var.sqrt(),
        x => f64::from(x.sqrt()),
    };

    // 2. Tiled input patch embedding (context patches -> state[0..c], future patches -> state[c+1..n])
    let padding = c * PATCH - history.len();
    a.key_mask[..n].fill(true);
    a.key_mask[..c].fill(false);

    for p0 in (0..c).step_by(TILE) {
        let cnt = (c - p0).min(TILE);
        a.tile_patches[..cnt * IN_WIDTH].fill(0.0);
        for local in 0..cnt {
            let p = p0 + local;
            for j in 0..PATCH {
                let t = p * PATCH + j;
                let off = local * IN_WIDTH + j;
                a.tile_patches[off] = (t as f32 - (c * PATCH) as f32) / 8192.0;
                if t >= padding && history[t - padding].is_finite() {
                    a.key_mask[p] = true;
                    a.tile_patches[off + PATCH] =
                        (((f64::from(history[t - padding]) - loc) / scale) as f32).asinh();
                    a.tile_patches[off + PATCH * 2] = 1.0;
                }
            }
        }
        fp32_mat_bias::<IN_WIDTH, FF>(w, OFF_IN_HID_W, OFF_IN_HID_B, &a.tile_patches, cnt, &mut a.tile_ff);
        relu_inplace(&mut a.tile_ff[..cnt * FF]);
        fp16_mat_bias::<FF, D>(w, OFF_IN_OUT_W, OFF_IN_OUT_B, &a.tile_ff, cnt, &mut a.state[p0 * D..(p0 + cnt) * D]);
        fp32_mat_bias::<IN_WIDTH, D>(w, OFF_IN_RES_W, OFF_IN_RES_B, &a.tile_patches, cnt, &mut a.tile_tmp);
        add_inplace(&mut a.state[p0 * D..(p0 + cnt) * D], &a.tile_tmp[..cnt * D]);
    }

    // Shared register token at state[c]
    for j in 0..D {
        a.state[c * D + j] = read_f32(w, OFF_REG + j * 4);
    }

    // Future patches in TILE chunks -> state[c+1..n]
    for f0 in (0..f).step_by(TILE) {
        let cnt = (f - f0).min(TILE);
        a.tile_patches[..cnt * IN_WIDTH].fill(0.0);
        for local in 0..cnt {
            let fp = f0 + local;
            for j in 0..PATCH {
                a.tile_patches[local * IN_WIDTH + j] = (fp * PATCH + j) as f32 / 8192.0;
            }
        }
        fp32_mat_bias::<IN_WIDTH, FF>(w, OFF_IN_HID_W, OFF_IN_HID_B, &a.tile_patches, cnt, &mut a.tile_ff);
        relu_inplace(&mut a.tile_ff[..cnt * FF]);
        let dst_start = (c + 1 + f0) * D;
        let dst_end = dst_start + cnt * D;
        fp16_mat_bias::<FF, D>(w, OFF_IN_OUT_W, OFF_IN_OUT_B, &a.tile_ff, cnt, &mut a.state[dst_start..dst_end]);
        fp32_mat_bias::<IN_WIDTH, D>(w, OFF_IN_RES_W, OFF_IN_RES_B, &a.tile_patches, cnt, &mut a.tile_tmp);
        add_inplace(&mut a.state[dst_start..dst_end], &a.tile_tmp[..cnt * D]);
    }

    // Count active (unmasked) keys once -> compact k_heads/v_heads contain ZERO masked entries!
    let n_active = a.key_mask[..n].iter().filter(|&&m| m).count();
    let head_stride = n_active * HEAD_DIM;

    // 3. 12 Encoder layers (L2-tiled 4-query head-major attention + 32-token tiled O@V & FFN)
    for layer_idx in 0..LAYERS {
        let base = LAYER_OFFSETS[layer_idx];
        let is_q8_ov = layer_has_q8_ov(layer_idx);
        let is_q8_wi = layer_has_q8_wi(layer_idx);
        let is_q8_wo = layer_has_q8_wo(layer_idx);
        let off_ff_norm = base + l_ff_norm(layer_idx);
        let off_wi = base + l_wi(layer_idx);
        let off_wo = base + l_wo(layer_idx);
        let first_query = if layer_idx + 1 == LAYERS { c + 1 } else { 0 };

        // 3a. Project K (Q6_G64) & V (Q8_G64) into compacted head-major [head][active_k][64]
        let mut active_idx = 0usize;
        for t0 in (0..n).step_by(TILE) {
            let cnt = (n - t0).min(TILE);
            rms_norm(&a.state[t0 * D..(t0 + cnt) * D], w, base + L_TIME_NORM, cnt, &mut a.tile_x);
            a.quant.prepare::<D, false>(&a.tile_x, cnt);
            q6_mat_prepared::<D, D, false>(w, base + L_K, &a.quant, cnt, &mut a.tile_tmp);
            let mut k_idx = active_idx;
            for local in 0..cnt {
                let pos = t0 + local;
                if !a.key_mask[pos] {
                    continue;
                }
                let angles = &a.rope[pos * (HEAD_DIM / 2)..(pos + 1) * (HEAD_DIM / 2)];
                let row = &mut a.tile_tmp[local * D..(local + 1) * D];
                for h in 0..HEADS {
                    let slice = &mut row[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                    rotate_head(slice, angles);
                    let dst_off = h * head_stride + k_idx * HEAD_DIM;
                    a.k_heads[dst_off..dst_off + HEAD_DIM].copy_from_slice(slice);
                }
                k_idx += 1;
            }
            q8_mat_prepared::<D, D>(w, base + L_V, &a.quant, cnt, &mut a.tile_tmp);
            let mut v_idx = active_idx;
            for local in 0..cnt {
                let pos = t0 + local;
                if !a.key_mask[pos] {
                    continue;
                }
                let row = &a.tile_tmp[local * D..(local + 1) * D];
                for h in 0..HEADS {
                    let dst_off = h * head_stride + v_idx * HEAD_DIM;
                    a.v_heads[dst_off..dst_off + HEAD_DIM]
                        .copy_from_slice(&row[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                }
                v_idx += 1;
            }
            active_idx = k_idx;
        }

        // 3b. L2-cached head-outer, 4-query batched attention + time_out residual in 32-token tiles
        for t0 in (first_query..n).step_by(TILE) {
            let cnt = (n - t0).min(TILE);
            rms_norm(&a.state[t0 * D..(t0 + cnt) * D], w, base + L_TIME_NORM, cnt, &mut a.tile_x);
            a.quant.prepare::<D, false>(&a.tile_x, cnt);
            q6_mat_prepared::<D, D, false>(w, base + L_Q, &a.quant, cnt, &mut a.tile_ff);

            // Rotate all Q heads for this tile once (stored in tile_ff[..cnt*D])
            for local in 0..cnt {
                let pos = t0 + local;
                let angles = &a.rope[pos * (HEAD_DIM / 2)..(pos + 1) * (HEAD_DIM / 2)];
                let q_row = &mut a.tile_ff[local * D..(local + 1) * D];
                for h in 0..HEADS {
                    rotate_head(&mut q_row[h * HEAD_DIM..(h + 1) * HEAD_DIM], angles);
                }
            }

            // Head-outer loop keeps ONE head's K & V (~296 KB max) hot in L2 cache for all cnt queries!
            for h in 0..HEADS {
                let k_base = a.k_heads[h * head_stride..].as_ptr();
                let v_base = a.v_heads[h * head_stride..].as_ptr();
                let h_off = h * HEAD_DIM;

                let mut local = 0;
                while local + 4 <= cnt {
                    let q0 = a.tile_ff[local * D + h_off..].as_ptr();
                    let q1 = a.tile_ff[(local + 1) * D + h_off..].as_ptr();
                    let q2 = a.tile_ff[(local + 2) * D + h_off..].as_ptr();
                    let q3 = a.tile_ff[(local + 3) * D + h_off..].as_ptr();
                    let mut m0 = f32::NEG_INFINITY;
                    let mut m1 = f32::NEG_INFINITY;
                    let mut m2 = f32::NEG_INFINITY;
                    let mut m3 = f32::NEG_INFINITY;
                    for k in 0..n_active {
                        let (s0, s1, s2, s3) = unsafe { dot4_head64(q0, q1, q2, q3, k_base.add(k * HEAD_DIM)) };
                        a.scores0[k] = s0;
                        a.scores1[k] = s1;
                        a.scores2[k] = s2;
                        a.scores3[k] = s3;
                        if s0 > m0 { m0 = s0; }
                        if s1 > m1 { m1 = s1; }
                        if s2 > m2 { m2 = s2; }
                        if s3 > m3 { m3 = s3; }
                    }
                    softmax_and_accum_v(&mut a.scores0, m0, n_active, v_base, a.tile_x[local * D + h_off..].as_mut_ptr());
                    softmax_and_accum_v(&mut a.scores1, m1, n_active, v_base, a.tile_x[(local + 1) * D + h_off..].as_mut_ptr());
                    softmax_and_accum_v(&mut a.scores2, m2, n_active, v_base, a.tile_x[(local + 2) * D + h_off..].as_mut_ptr());
                    softmax_and_accum_v(&mut a.scores3, m3, n_active, v_base, a.tile_x[(local + 3) * D + h_off..].as_mut_ptr());
                    local += 4;
                }
                while local < cnt {
                    let qp = a.tile_ff[local * D + h_off..].as_ptr();
                    let mut max_s = f32::NEG_INFINITY;
                    for k in 0..n_active {
                        let s = dot_head64(qp, unsafe { k_base.add(k * HEAD_DIM) });
                        a.scores0[k] = s;
                        if s > max_s { max_s = s; }
                    }
                    softmax_and_accum_v(&mut a.scores0, max_s, n_active, v_base, a.tile_x[local * D + h_off..].as_mut_ptr());
                    local += 1;
                }
            }

            a.quant.prepare::<D, false>(&a.tile_x, cnt);
            q6_mat_prepared::<D, D, false>(w, base + L_O, &a.quant, cnt, &mut a.tile_tmp);
            add_inplace(&mut a.state[t0 * D..(t0 + cnt) * D], &a.tile_tmp[..cnt * D]);
        }

        // 3c. Token-local exact diagonal-split O@V + wo-sorted FFN (wi -> ReLU -> wo) in 32-token tiles
        for t0 in (first_query..n).step_by(TILE) {
            let cnt = (n - t0).min(TILE);
            let st_slice = &mut a.state[t0 * D..(t0 + cnt) * D];

            // Exact full-rank diagonal-split fused singleton group projection O@V
            rms_norm(st_slice, w, base + L_GROUP_NORM, cnt, &mut a.tile_x);
            a.quant.prepare::<D, false>(&a.tile_x, cnt);
            if is_q8_ov {
                q8_mat_prepared::<D, D>(w, base + L_GROUP_OV, &a.quant, cnt, &mut a.tile_tmp);
            } else {
                q6_mat_prepared::<D, D, false>(w, base + L_GROUP_OV, &a.quant, cnt, &mut a.tile_tmp);
            }
            add_ov_diag_residual(st_slice, &a.tile_tmp, &a.tile_x, w, base + L_GROUP_OV_DIAG, cnt);

            // FFN: wi (Q8_G64 on L0,1,11; Q6_G64 on L2..10) -> ReLU -> wo (Q8_G64 on L11; Q6_G64 on L0..10)
            rms_norm(st_slice, w, off_ff_norm, cnt, &mut a.tile_x);
            a.quant.prepare::<D, false>(&a.tile_x, cnt);
            if is_q8_wi {
                q8_mat_prepared::<D, FF>(w, off_wi, &a.quant, cnt, &mut a.tile_ff);
            } else {
                q6_mat_prepared::<D, FF, false>(w, off_wi, &a.quant, cnt, &mut a.tile_ff);
            }
            relu_inplace(&mut a.tile_ff[..cnt * FF]);
            if is_q8_wo {
                a.quant.prepare::<FF, false>(&a.tile_ff, cnt);
                q8_mat_prepared::<FF, D>(w, off_wo, &a.quant, cnt, &mut a.tile_tmp);
            } else {
                a.quant.prepare::<FF, true>(&a.tile_ff, cnt);
                q6_mat_prepared::<FF, D, true>(w, off_wo, &a.quant, cnt, &mut a.tile_tmp);
            }
            add_inplace(st_slice, &a.tile_tmp[..cnt * D]);
        }
    }

    // 4. Final RMSNorm + output patch residual MLP in 32-token tiles
    let scale32 = scale as f32;
    let loc32 = loc as f32;
    for f0 in (0..f).step_by(TILE) {
        let cnt = (f - f0).min(TILE);
        let src_start = (c + 1 + f0) * D;
        rms_norm(&a.state[src_start..src_start + cnt * D], w, OFF_FINAL_NORM, cnt, &mut a.tile_x);
        fp16_mat_bias::<D, FF>(w, OFF_OUT_HID_W, OFF_OUT_HID_B, &a.tile_x, cnt, &mut a.tile_ff);
        relu_inplace(&mut a.tile_ff[..cnt * FF]);
        fp32_mat_bias::<FF, OUT_WIDTH>(w, OFF_OUT_OUT_W, OFF_OUT_OUT_B, &a.tile_ff, cnt, &mut a.tile_out);
        fp32_mat_bias::<D, OUT_WIDTH>(w, OFF_OUT_RES_W, OFF_OUT_RES_B, &a.tile_x, cnt, &mut a.tile_tmp);
        add_inplace(&mut a.tile_out[..cnt * OUT_WIDTH], &a.tile_tmp[..cnt * OUT_WIDTH]);

        for local in 0..cnt {
            let fp = f0 + local;
            let step_base = fp * PATCH;
            for j in 0..PATCH {
                let t = step_base + j;
                if t >= horizon {
                    break;
                }
                for q in 0..Q {
                    let z = a.tile_out[local * OUT_WIDTH + q * PATCH + j];
                    result[t * Q + q] = f64::from(z.sinh() * scale32 + loc32);
                }
            }
        }
    }
}

// --- WASM C ABI (identical interface to handler.mjs) ---

struct State {
    weights: Vec<u8>,
    ready: bool,
    arena: Option<Box<Arena>>,
    history: [f32; MAX_CONTEXT],
    result: [f64; MAX_HORIZON * Q],
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State {
        weights: Vec::new(),
        ready: false,
        arena: None,
        history: [0.0; MAX_CONTEXT],
        result: [0.0; MAX_HORIZON * Q],
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn reserve_weights(size: usize) -> *mut u8 {
    STATE.with_borrow_mut(|s| {
        if size == 0 || size > ARTIFACT_BYTES || !s.weights.is_empty() {
            return std::ptr::null_mut();
        }
        s.weights = vec![0u8; size];
        s.weights.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn finish_weights() -> i32 {
    STATE.with_borrow_mut(|s| {
        if s.ready {
            return 0;
        }
        if !validate_artifact(&s.weights) {
            return 0;
        }
        s.arena = Some(Arena::new());
        s.ready = true;
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn history_ptr() -> *mut f32 {
    STATE.with_borrow_mut(|s| s.history.as_mut_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn result_ptr() -> *const f64 {
    STATE.with_borrow(|s| s.result.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn forecast(context: usize, horizon: usize) -> i32 {
    if !(1..=MAX_CONTEXT).contains(&context) || !(1..=MAX_HORIZON).contains(&horizon) {
        return 0;
    }
    STATE.with_borrow_mut(|s| {
        if !s.ready {
            return 0;
        }
        let State {
            weights,
            arena,
            history,
            result,
            ..
        } = &mut *s;
        let Some(arena) = arena.as_deref_mut() else {
            return 0;
        };
        let input = &history[..context];
        if !input.iter().all(|x| x.is_finite() || x.is_nan()) {
            return 0;
        }
        let out = &mut result[..horizon * Q];
        run_forecast(weights, input, horizon, out, arena);
        i32::from(out.iter().all(|x| x.is_finite()))
    })
}
