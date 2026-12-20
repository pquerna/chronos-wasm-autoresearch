//! Single-Worker Chronos-3-Small (`c3-small-1w`, `VARIANT_ID = 4`) mixed-precision engine.
//!
//! Uses a dynamic per-matrix format descriptor table parsed once at `finish_weights()`
//! supporting `Q8_G64`, `Q6_G64`, `Q4a_BLK4` (affine least-squares asymmetric 4-bit,
//! group 64, 144 B per 4-row block), `FP16`, and `Q12_G64` (12-bit symmetric, group 64,
//! 98 B per group, exact FP32 activations) to fit 12-layer `D=768, FF=3072` Chronos-3-Small
//! cleanly inside the 96 MB Cloudflare Workers WASM linear memory cap.

use super::*;

pub const FMT_Q8: u8 = 1;
pub const FMT_Q6: u8 = 2;
pub const FMT_Q4A: u8 = 3;
pub const FMT_FP16: u8 = 4;
pub const FMT_Q12: u8 = 5;
pub const FLAG_FWHT64: u32 = 1;

#[derive(Clone, Copy, Default)]
pub struct MatDesc {
    pub off: usize,
    pub fmt: u8,
}

#[derive(Clone, Copy, Default)]
pub struct LayerPlan {
    pub time_norm: usize,
    pub time_q: MatDesc,
    pub time_k: MatDesc,
    pub time_v: MatDesc,
    pub time_o: MatDesc,
    pub time_qnorm: usize,
    pub time_knorm: usize,
    pub time_logn: usize,
    pub grp_norm: usize,
    pub grp_q: MatDesc,
    pub grp_k: MatDesc,
    pub grp_v: MatDesc,
    pub grp_o: MatDesc,
    pub grp_qnorm: usize,
    pub grp_knorm: usize,
    pub grp_logn: usize,
    pub grp_phase: usize,
    pub ff_norm: usize,
    pub ff_wi: MatDesc,
    pub ff_wo: MatDesc,
}

#[derive(Clone)]
pub struct WeightPlan {
    pub use_fwht64: bool,
    pub in_hid_w: usize,
    pub in_hid_b: usize,
    pub in_out_w: MatDesc,
    pub in_out_b: usize,
    pub in_res_w: usize,
    pub in_res_b: usize,
    pub frame_hid_w: usize,
    pub frame_hid_b: usize,
    pub frame_out_w: MatDesc,
    pub frame_out_b: usize,
    pub frame_res_w: usize,
    pub frame_res_b: usize,
    pub text_sentinel: usize,
    pub text_tags: usize,
    pub text_proj_hid_w: MatDesc,
    pub text_proj_hid_b: usize,
    pub text_proj_out_w: MatDesc,
    pub text_proj_out_b: usize,
    pub text_proj_res_w: MatDesc,
    pub text_proj_res_b: usize,
    pub reg: usize,
    pub layers: [LayerPlan; NUM_LAYERS],
    pub final_norm: usize,
    pub out_hid_w: MatDesc,
    pub out_hid_b: usize,
    pub out_out_w: MatDesc,
    pub out_out_b: usize,
    pub out_res_w: MatDesc,
    pub out_res_b: usize,
}

impl Default for WeightPlan {
    fn default() -> Self {
        Self {
            use_fwht64: false,
            in_hid_w: 0,
            in_hid_b: 0,
            in_out_w: MatDesc::default(),
            in_out_b: 0,
            in_res_w: 0,
            in_res_b: 0,
            frame_hid_w: 0,
            frame_hid_b: 0,
            frame_out_w: MatDesc::default(),
            frame_out_b: 0,
            frame_res_w: 0,
            frame_res_b: 0,
            text_sentinel: 0,
            text_tags: 0,
            text_proj_hid_w: MatDesc::default(),
            text_proj_hid_b: 0,
            text_proj_out_w: MatDesc::default(),
            text_proj_out_b: 0,
            text_proj_res_w: MatDesc::default(),
            text_proj_res_b: 0,
            reg: 0,
            layers: [LayerPlan::default(); NUM_LAYERS],
            final_norm: 0,
            out_hid_w: MatDesc::default(),
            out_hid_b: 0,
            out_out_w: MatDesc::default(),
            out_out_b: 0,
            out_res_w: MatDesc::default(),
            out_res_b: 0,
        }
    }
}

pub const fn q4a_blk4_bytes(rows: usize, cols: usize) -> usize {
    assert!(rows % 4 == 0 && cols % 64 == 0);
    (rows / 4) * (cols / 64) * 144
}

pub const fn q12_g64_bytes(rows: usize, cols: usize) -> usize {
    assert!(cols % 64 == 0);
    rows * (cols / 64) * 98
}

fn mat_payload_bytes(fmt: u8, rows: usize, cols: usize) -> Option<usize> {
    match fmt {
        FMT_Q8 if cols % 64 == 0 => Some(q8_bytes(rows, cols)),
        FMT_Q6 if cols % 64 == 0 => Some(q6_bytes(rows, cols)),
        FMT_Q4A if rows % 4 == 0 && cols % 64 == 0 => Some(q4a_blk4_bytes(rows, cols)),
        FMT_FP16 => Some(fp16_bytes(rows, cols)),
        FMT_Q12 if cols % 64 == 0 => Some(q12_g64_bytes(rows, cols)),
        _ => None,
    }
}

impl WeightPlan {
    #[allow(clippy::field_reassign_with_default)]
    pub fn parse(w: &[u8]) -> Option<Self> {
        if w.len() < 16 || &w[0..8] != b"C3EDGE01" {
            return None;
        }
        let vid = u32::from_le_bytes(w[8..12].try_into().ok()?);
        if vid != VARIANT_ID {
            return None;
        }
        let flags = u32::from_le_bytes(w[12..16].try_into().ok()?);
        let mut pos = 16usize;
        let take_raw = |pos: &mut usize, n: usize| -> Option<usize> {
            let start = *pos;
            let end = start.checked_add(n)?;
            if end > w.len() {
                return None;
            }
            *pos = end;
            Some(start)
        };
        let take_mat = |pos: &mut usize, rows: usize, cols: usize| -> Option<MatDesc> {
            let tag_off = take_raw(pos, 4)?;
            let tag = u32::from_le_bytes(w[tag_off..tag_off + 4].try_into().ok()?);
            if tag > u8::MAX as u32 {
                return None;
            }
            let fmt = tag as u8;
            let nbytes = mat_payload_bytes(fmt, rows, cols)?;
            let off = take_raw(pos, nbytes)?;
            Some(MatDesc { off, fmt })
        };

        let mut plan = Self::default();
        plan.use_fwht64 = (flags & FLAG_FWHT64) != 0;
        // Front
        plan.in_hid_w = take_raw(&mut pos, fp16_bytes(FF, IN_WIDTH))?;
        plan.in_hid_b = take_raw(&mut pos, vec_bytes(FF))?;
        plan.in_out_w = take_mat(&mut pos, D, FF)?;
        plan.in_out_b = take_raw(&mut pos, vec_bytes(D))?;
        plan.in_res_w = take_raw(&mut pos, fp16_bytes(D, IN_WIDTH))?;
        plan.in_res_b = take_raw(&mut pos, vec_bytes(D))?;
        plan.frame_hid_w = take_raw(&mut pos, fp16_bytes(FF, FRAME_IN))?;
        plan.frame_hid_b = take_raw(&mut pos, vec_bytes(FF))?;
        plan.frame_out_w = take_mat(&mut pos, D, FF)?;
        plan.frame_out_b = take_raw(&mut pos, vec_bytes(D))?;
        plan.frame_res_w = take_raw(&mut pos, fp16_bytes(D, FRAME_IN))?;
        plan.frame_res_b = take_raw(&mut pos, vec_bytes(D))?;
        plan.text_sentinel = take_raw(&mut pos, vec_bytes(D))?;
        plan.text_tags = take_raw(&mut pos, vec_bytes(NUM_ROW_TAGS * TEXT_EMBED_DIM))?;
        plan.text_proj_hid_w = take_mat(&mut pos, FF, TEXT_EMBED_DIM)?;
        plan.text_proj_hid_b = take_raw(&mut pos, vec_bytes(FF))?;
        plan.text_proj_out_w = take_mat(&mut pos, D, FF)?;
        plan.text_proj_out_b = take_raw(&mut pos, vec_bytes(D))?;
        plan.text_proj_res_w = take_mat(&mut pos, D, TEXT_EMBED_DIM)?;
        plan.text_proj_res_b = take_raw(&mut pos, vec_bytes(D))?;
        plan.reg = take_raw(&mut pos, vec_bytes(D))?;

        // 12 Encoder Layers
        for li in 0..NUM_LAYERS {
            let l = &mut plan.layers[li];
            l.time_norm = take_raw(&mut pos, vec_bytes(D))?;
            l.time_q = take_mat(&mut pos, D, D)?;
            l.time_k = take_mat(&mut pos, D, D)?;
            l.time_v = take_mat(&mut pos, D, D)?;
            l.time_o = take_mat(&mut pos, D, D)?;
            l.time_qnorm = take_raw(&mut pos, vec_bytes(HEAD_DIM))?;
            l.time_knorm = take_raw(&mut pos, vec_bytes(HEAD_DIM))?;
            l.time_logn = take_raw(&mut pos, vec_bytes(HEADS))?;
            l.grp_norm = take_raw(&mut pos, vec_bytes(D))?;
            l.grp_q = take_mat(&mut pos, D, D)?;
            l.grp_k = take_mat(&mut pos, D, D)?;
            l.grp_v = take_mat(&mut pos, D, D)?;
            l.grp_o = take_mat(&mut pos, D, D)?;
            l.grp_qnorm = take_raw(&mut pos, vec_bytes(HEAD_DIM))?;
            l.grp_knorm = take_raw(&mut pos, vec_bytes(HEAD_DIM))?;
            l.grp_logn = take_raw(&mut pos, vec_bytes(HEADS))?;
            l.grp_phase = take_raw(&mut pos, vec_bytes(HEADS * D))?;
            l.ff_norm = take_raw(&mut pos, vec_bytes(D))?;
            l.ff_wi = take_mat(&mut pos, FF, D)?;
            l.ff_wo = take_mat(&mut pos, D, FF)?;
        }

        // Back (core forecasting head)
        plan.final_norm = take_raw(&mut pos, vec_bytes(D))?;
        plan.out_hid_w = take_mat(&mut pos, FF, D)?;
        plan.out_hid_b = take_raw(&mut pos, vec_bytes(FF))?;
        plan.out_out_w = take_mat(&mut pos, OUT_WIDTH, FF)?;
        plan.out_out_b = take_raw(&mut pos, vec_bytes(OUT_WIDTH))?;
        plan.out_res_w = take_mat(&mut pos, OUT_WIDTH, D)?;
        plan.out_res_b = take_raw(&mut pos, vec_bytes(OUT_WIDTH))?;

        if pos != w.len() {
            return None;
        }
        Some(plan)
    }
}

/// Normalized 64-point Walsh-Hadamard transform (`H_64 / 8`, orthogonal & symmetric) in WASM SIMD.
#[inline(always)]
pub fn fwht64_group(src: &[f32; 64], dst: &mut [f32; 64]) {
    let sign_pm = u32x4(0, 0x8000_0000, 0, 0x8000_0000);
    let sign_ppmm = u32x4(0, 0, 0x8000_0000, 0x8000_0000);
    let inv8 = f32x4_splat(0.125);
    // SAFETY: `src` and `dst` are fixed-size `[f32; 64]` arrays; all 16 4-lane accesses are in bounds.
    unsafe {
        let sp = src.as_ptr();
        let mut v = [f32x4_splat(0.0); 16];
        for i in 0..16 {
            let x = v128_load(sp.add(i * 4).cast());
            // Stage 1: stride 1
            let ev = i32x4_shuffle::<0, 0, 2, 2>(x, x);
            let od = i32x4_shuffle::<1, 1, 3, 3>(x, x);
            let s1 = f32x4_add(ev, v128_xor(od, sign_pm));
            // Stage 2: stride 2
            let lo = i32x4_shuffle::<0, 1, 0, 1>(s1, s1);
            let hi = i32x4_shuffle::<2, 3, 2, 3>(s1, s1);
            v[i] = f32x4_add(lo, v128_xor(hi, sign_ppmm));
        }
        // Stage 3: stride 4 (pairs of v128)
        for k in (0..16).step_by(2) {
            let a = v[k];
            let b = v[k + 1];
            v[k] = f32x4_add(a, b);
            v[k + 1] = f32x4_sub(a, b);
        }
        // Stage 4: stride 8
        for k in (0..16).step_by(4) {
            for j in 0..2 {
                let a = v[k + j];
                let b = v[k + j + 2];
                v[k + j] = f32x4_add(a, b);
                v[k + j + 2] = f32x4_sub(a, b);
            }
        }
        // Stage 5: stride 16
        for k in (0..16).step_by(8) {
            for j in 0..4 {
                let a = v[k + j];
                let b = v[k + j + 4];
                v[k + j] = f32x4_add(a, b);
                v[k + j + 4] = f32x4_sub(a, b);
            }
        }
        // Stage 6: stride 32 + 1/8 scale
        let dp = dst.as_mut_ptr();
        for j in 0..8 {
            let a = v[j];
            let b = v[j + 8];
            v128_store(dp.add(j * 4).cast(), f32x4_mul(f32x4_add(a, b), inv8));
            v128_store(dp.add((j + 8) * 4).cast(), f32x4_mul(f32x4_sub(a, b), inv8));
        }
    }
}

/// Prepare `QuantTile` for `c3-small-1w`, optionally applying orthogonal `H_64` rotation per 64-element group.
#[inline(never)]
pub fn prepare_qt_1w(qt: &mut QuantTile, in_dim: usize, x: &[f32], n: usize, use_fwht64: bool) {
    if !use_fwht64 {
        qt.prepare(in_dim, x, n);
        return;
    }
    assert!(in_dim % 64 == 0 && in_dim <= FF && n <= TILE && x.len() >= n * in_dim);
    let ng = in_dim >> 6;
    let mut rot = [0.0f32; FF];
    for t in 0..n {
        let row_src = &x[t * in_dim..(t + 1) * in_dim];
        for g in 0..ng {
            let src_g: &[f32; 64] = row_src[g * 64..(g + 1) * 64].try_into().unwrap();
            let dst_g: &mut [f32; 64] = (&mut rot[g * 64..(g + 1) * 64]).try_into().unwrap();
            fwht64_group(src_g, dst_g);
        }
        // Quantize rotated row into slot `t` of `qt` (and compute rotated group sums).
        let mut m0 = f32x4_splat(0.0);
        let mut m1 = f32x4_splat(0.0);
        let mut m2 = f32x4_splat(0.0);
        let mut m3 = f32x4_splat(0.0);
        // SAFETY: `in_dim <= FF` and `t < n <= TILE` verified by release `assert!`.
        unsafe {
            let rp = rot.as_ptr();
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
            *qt.scales.as_mut_ptr().add(t) = scale;
            let inv = f32x4_splat(if scale > 0.0 { scale.recip() } else { 0.0 });
            let vp = qt.vals.as_mut_ptr().add(t * 64);
            for g in 0..ng {
                let sp = rp.add(g * 64);
                let dp = vp.add(g * QT_GRP_STRIDE);
                // Note: for H_64, sum(H_64 * x) = sqrt(64) * (H_64 * x)[0] = 8.0 * rot[g * 64]!
                // Wait: compute exact sum of rotated elements (needed for Q4a zero-point term).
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
                *qt.gsums.as_mut_ptr().add(g * TILE + t) = gsum;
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

/// Prepare `QuantTile` in signed `i8` format (64 bytes per token per 64-element group, reusing `qt.vals`
/// with 0 extra RAM), optionally applying orthogonal `H_64` rotation per 64-element group.
#[inline(never)]
pub fn prepare_qt_i8_1w(qt: &mut QuantTile, in_dim: usize, x: &[f32], n: usize, use_fwht64: bool) {
    assert!(in_dim % 64 == 0 && in_dim <= FF && n <= TILE && x.len() >= n * in_dim);
    let ng = in_dim >> 6;
    let mut rot = [0.0f32; FF];
    for t in 0..n {
        let row_src = &x[t * in_dim..(t + 1) * in_dim];
        let rp = if use_fwht64 {
            for g in 0..ng {
                let src_g: &[f32; 64] = row_src[g * 64..(g + 1) * 64].try_into().unwrap();
                let dst_g: &mut [f32; 64] = (&mut rot[g * 64..(g + 1) * 64]).try_into().unwrap();
                fwht64_group(src_g, dst_g);
            }
            rot.as_ptr()
        } else {
            row_src.as_ptr()
        };
        let mut m0 = f32x4_splat(0.0);
        let mut m1 = f32x4_splat(0.0);
        let mut m2 = f32x4_splat(0.0);
        let mut m3 = f32x4_splat(0.0);
        // SAFETY: `rp` points to `in_dim <= FF` f32s and `t < n <= TILE`.
        unsafe {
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
            let scale = max_abs / 127.0;
            *qt.scales.as_mut_ptr().add(t) = scale;
            let inv_s = if scale > 0.0 { scale.recip() } else { 0.0 };
            let inv = f32x4_splat(inv_s);
            let vp = (qt.vals.as_mut_ptr() as *mut u8).add(t * 64);
            for g in 0..ng {
                let sp = rp.add(g * 64);
                let dp = vp.add(g * QT_GRP_STRIDE);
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
                *qt.gsums.as_mut_ptr().add(g * TILE + t) = gsum * inv_s;
                for j in (0..64).step_by(16) {
                    let q0 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(sp.add(j).cast()), inv)));
                    let q1 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(sp.add(j + 4).cast()), inv)));
                    let q2 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(sp.add(j + 8).cast()), inv)));
                    let q3 = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v128_load(sp.add(j + 12).cast()), inv)));
                    let h01 = i16x8_narrow_i32x4(q0, q1);
                    let h23 = i16x8_narrow_i32x4(q2, q3);
                    v128_store(dp.add(j).cast(), i8x16_narrow_i16x8(h01, h23));
                }
            }
        }
    }
}

/// 4-row blocked `Q4a_BLK4` tile kernel using single-pass signed `i8` activations + `u4` weights in
/// `[0, 15]` via `vpdpbusd` (`i32x4_relaxed_dot_i8x16_i7x16_add`).
/// Folds `w_zero * (gsum / x_scale)` into a single accumulator per token, enabling `T = 8` token tiling
/// with all 8 accumulators kept live in XMM registers and 16 `vpdpbusd` per token per group.
///
/// # Safety
/// Caller guarantees `rs_ptr`, `rz_ptr`, `rq_ptr` cover `IN / 64` groups x 4 rows,
/// `xp` covers `IN` `i8` bytes per token (`QT_GRP_STRIDE`-strided), `xsp` and `xgs`
/// cover `T` tokens, and `yp` is writable for `T` tokens x 4 columns (`out_dim`-strided).
#[inline(always)]
unsafe fn q4a_blk4_i8_tile<const IN: usize, const T: usize>(
    rs_ptr: *const u8,
    rz_ptr: *const u8,
    rq_ptr: *const u8,
    xp: *const u8,
    xsp: *const f32,
    xgs: *const f32,
    out_dim: usize,
    yp: *mut f32,
) {
    const { assert!(IN % 64 == 0 && T >= 1 && T <= 8) };
    let ng = IN / 64;
    let mask_0f = u8x16_splat(0x0F);
    let mut a0 = f32x4_splat(0.0);
    let mut a1 = f32x4_splat(0.0);
    let mut a2 = f32x4_splat(0.0);
    let mut a3 = f32x4_splat(0.0);
    let mut a4 = f32x4_splat(0.0);
    let mut a5 = f32x4_splat(0.0);
    let mut a6 = f32x4_splat(0.0);
    let mut a7 = f32x4_splat(0.0);
    let mut w_buf = [i32x4_splat(0); 16];
    // SAFETY: Caller guarantees all pointer ranges match `IN`, `T`, and `out_dim`.
    unsafe {
        for g in 0..ng {
            let w_scale_v = f16x4_load_to_f32x4(rs_ptr.add(g * 8));
            let w_zero_v = f16x4_load_to_f32x4(rz_ptr.add(g * 8));
            let wp_g = rq_ptr.add(g * 128);
            let xp_g = xp.add(g * QT_GRP_STRIDE);
            let gs_g = xgs.add(g * TILE);

            // Unpack 4 rows x 32 packed bytes once into `w_buf` (values in 0..=15 -> valid `i7x16`).
            macro_rules! unpack_row {
                ($r4:expr) => {{
                    let rp = wp_g.add($r4 * 32);
                    let b0 = v128_load(rp.cast());
                    let b1 = v128_load(rp.add(16).cast());
                    w_buf[$r4] = v128_and(b0, mask_0f);
                    w_buf[4 + $r4] = u8x16_shr(b0, 4);
                    w_buf[8 + $r4] = v128_and(b1, mask_0f);
                    w_buf[12 + $r4] = u8x16_shr(b1, 4);
                }};
            }
            unpack_row!(0);
            unpack_row!(1);
            unpack_row!(2);
            unpack_row!(3);

            macro_rules! do_tok {
                ($t:expr, $acc:ident) => {
                    if T > $t {
                        let xp_t = xp_g.add($t * 64);
                        let mut d0 = i32x4_splat(0);
                        let mut d1 = i32x4_splat(0);
                        let mut d2 = i32x4_splat(0);
                        let mut d3 = i32x4_splat(0);
                        macro_rules! c16 {
                            ($ci:expr, $off:expr) => {{
                                let xv = v128_load(xp_t.add($off).cast());
                                d0 = i32x4_relaxed_dot_i8x16_i7x16_add(xv, w_buf[$ci * 4], d0);
                                d1 = i32x4_relaxed_dot_i8x16_i7x16_add(xv, w_buf[$ci * 4 + 1], d1);
                                d2 = i32x4_relaxed_dot_i8x16_i7x16_add(xv, w_buf[$ci * 4 + 2], d2);
                                d3 = i32x4_relaxed_dot_i8x16_i7x16_add(xv, w_buf[$ci * 4 + 3], d3);
                            }};
                        }
                        c16!(0, 0);
                        c16!(1, 16);
                        c16!(2, 32);
                        c16!(3, 48);
                        let dots = hsum4_i32x4(d0, d1, d2, d3);
                        $acc = f32x4_relaxed_madd(f32x4_convert_i32x4(dots), w_scale_v, $acc);
                        $acc = f32x4_relaxed_madd(f32x4_splat(*gs_g.add($t)), w_zero_v, $acc);
                    }
                };
            }
            do_tok!(0, a0);
            do_tok!(1, a1);
            do_tok!(2, a2);
            do_tok!(3, a3);
            do_tok!(4, a4);
            do_tok!(5, a5);
            do_tok!(6, a6);
            do_tok!(7, a7);
        }
        v128_store(yp.cast(), f32x4_mul(a0, f32x4_splat(*xsp)));
        if T > 1 { v128_store(yp.add(out_dim).cast(), f32x4_mul(a1, f32x4_splat(*xsp.add(1)))); }
        if T > 2 { v128_store(yp.add(2 * out_dim).cast(), f32x4_mul(a2, f32x4_splat(*xsp.add(2)))); }
        if T > 3 { v128_store(yp.add(3 * out_dim).cast(), f32x4_mul(a3, f32x4_splat(*xsp.add(3)))); }
        if T > 4 { v128_store(yp.add(4 * out_dim).cast(), f32x4_mul(a4, f32x4_splat(*xsp.add(4)))); }
        if T > 5 { v128_store(yp.add(5 * out_dim).cast(), f32x4_mul(a5, f32x4_splat(*xsp.add(5)))); }
        if T > 6 { v128_store(yp.add(6 * out_dim).cast(), f32x4_mul(a6, f32x4_splat(*xsp.add(6)))); }
        if T > 7 { v128_store(yp.add(7 * out_dim).cast(), f32x4_mul(a7, f32x4_splat(*xsp.add(7)))); }
    }
}

#[inline(never)]
pub fn q4a_blk4_i8_mat<const IN: usize>(
    w: &[u8],
    mat_off: usize,
    out_dim: usize,
    qt: &QuantTile,
    n: usize,
    y: &mut [f32],
) {
    const { assert!(IN % 64 == 0) };
    assert!(out_dim % 4 == 0 && n <= TILE && y.len() >= n * out_dim);
    let ng = IN / 64;
    let blk_bytes = ng * 144;
    let nb = out_dim >> 2;
    let w_base = w[mat_off..mat_off + nb * blk_bytes].as_ptr();
    let xp_base = qt.vals.as_ptr() as *const u8;
    let xsp_base = qt.scales.as_ptr();
    let xgs_base = qt.gsums.as_ptr();
    let y_base = y.as_mut_ptr();
    for rb in 0..nb {
        let r = rb * 4;
        // SAFETY: Release `assert!` and slice indexing verified `w`, `qt`, and `y` cover all `nb` 4-row blocks and `n <= TILE` tokens.
        unsafe {
            let blk = w_base.add(rb * blk_bytes);
            let rs_ptr = blk;
            let rz_ptr = blk.add(ng * 8);
            let rq_ptr = blk.add(ng * 16);
            let mut token = 0;
            while token < n {
                let rem = n - token;
                let xp = xp_base.add(token * 64);
                let xsp = xsp_base.add(token);
                let xgs = xgs_base.add(token);
                let yp = y_base.add(token * out_dim + r);
                if rem >= 8 {
                    q4a_blk4_i8_tile::<IN, 8>(rs_ptr, rz_ptr, rq_ptr, xp, xsp, xgs, out_dim, yp);
                    token += 8;
                } else if rem >= 4 {
                    q4a_blk4_i8_tile::<IN, 4>(rs_ptr, rz_ptr, rq_ptr, xp, xsp, xgs, out_dim, yp);
                    token += 4;
                } else {
                    match rem {
                        1 => q4a_blk4_i8_tile::<IN, 1>(rs_ptr, rz_ptr, rq_ptr, xp, xsp, xgs, out_dim, yp),
                        2 => q4a_blk4_i8_tile::<IN, 2>(rs_ptr, rz_ptr, rq_ptr, xp, xsp, xgs, out_dim, yp),
                        _ => q4a_blk4_i8_tile::<IN, 3>(rs_ptr, rz_ptr, rq_ptr, xp, xsp, xgs, out_dim, yp),
                    }
                    break;
                }
            }
        }
    }
}

/// 4-row blocked affine least-squares asymmetric 4-bit tile kernel (`Q4a_BLK4`, group 64).
///
/// # Safety
/// Caller guarantees `rs_ptr`, `rz_ptr`, `rq_ptr` cover `IN / 64` groups x 4 rows,
/// `xp` covers `IN` `i16` values per token (`QT_GRP_STRIDE`-strided), `xsp` and `xgs`
/// cover `T` tokens, and `yp` is writable for `T` tokens x 4 columns (`out_dim`-strided).
#[inline(always)]
unsafe fn q4a_blk4_tile<const IN: usize, const T: usize>(
    rs_ptr: *const u8,
    rz_ptr: *const u8,
    rq_ptr: *const u8,
    xp: *const i16,
    xsp: *const f32,
    xgs: *const f32,
    out_dim: usize,
    yp: *mut f32,
) {
    const { assert!(IN % 64 == 0 && T >= 1 && T <= 4) };
    let ng = IN / 64;
    let mask_0f = u8x16_splat(0x0F);
    let mut as0 = f32x4_splat(0.0);
    let mut as1 = f32x4_splat(0.0);
    let mut as2 = f32x4_splat(0.0);
    let mut as3 = f32x4_splat(0.0);
    let mut az0 = f32x4_splat(0.0);
    let mut az1 = f32x4_splat(0.0);
    let mut az2 = f32x4_splat(0.0);
    let mut az3 = f32x4_splat(0.0);
    // SAFETY: Caller guarantees all pointer ranges match `IN`, `T`, and `out_dim`.
    unsafe {
        for g in 0..ng {
            let w_scale_v = f16x4_load_to_f32x4(rs_ptr.add(g * 8));
            let w_zero_v = f16x4_load_to_f32x4(rz_ptr.add(g * 8));
            let wp_g = rq_ptr.add(g * 128);
            let xp_g = xp.add(g * QT_GRP_STRIDE);
            let gs_g = xgs.add(g * TILE);

            let (mut d0, mut d1, mut d2, mut d3);
            let mut e0 = i32x4_splat(0);
            let mut e1 = i32x4_splat(0);
            let mut e2 = i32x4_splat(0);
            let mut e3 = i32x4_splat(0);
            let mut f0 = i32x4_splat(0);
            let mut f1 = i32x4_splat(0);
            let mut f2 = i32x4_splat(0);
            let mut f3 = i32x4_splat(0);
            let mut h0 = i32x4_splat(0);
            let mut h1 = i32x4_splat(0);
            let mut h2 = i32x4_splat(0);
            let mut h3 = i32x4_splat(0);

            macro_rules! do_row {
                ($r4:expr, $dt0:ident, $dt1:ident, $dt2:ident, $dt3:ident) => {{
                    let rp = wp_g.add($r4 * 32);
                    let b0 = v128_load(rp.cast());
                    let b1 = v128_load(rp.add(16).cast());
                    let q0 = v128_and(b0, mask_0f);
                    let q1 = u8x16_shr(b0, 4);
                    let q2 = v128_and(b1, mask_0f);
                    let q3 = u8x16_shr(b1, 4);

                    let w0 = i16x8_extend_low_u8x16(q0);
                    let w1 = i16x8_extend_high_u8x16(q0);
                    let w2 = i16x8_extend_low_u8x16(q1);
                    let w3 = i16x8_extend_high_u8x16(q1);
                    $dt0 = dot32_i16x8(w0, w1, w2, w3, xp_g);
                    if T > 1 {
                        $dt1 = dot32_i16x8(w0, w1, w2, w3, xp_g.add(64));
                    }
                    if T > 2 {
                        $dt2 = dot32_i16x8(w0, w1, w2, w3, xp_g.add(128));
                    }
                    if T > 3 {
                        $dt3 = dot32_i16x8(w0, w1, w2, w3, xp_g.add(192));
                    }

                    let w4 = i16x8_extend_low_u8x16(q2);
                    let w5 = i16x8_extend_high_u8x16(q2);
                    let w6 = i16x8_extend_low_u8x16(q3);
                    let w7 = i16x8_extend_high_u8x16(q3);
                    $dt0 = i32x4_add($dt0, dot32_i16x8(w4, w5, w6, w7, xp_g.add(32)));
                    if T > 1 {
                        $dt1 = i32x4_add($dt1, dot32_i16x8(w4, w5, w6, w7, xp_g.add(96)));
                    }
                    if T > 2 {
                        $dt2 = i32x4_add($dt2, dot32_i16x8(w4, w5, w6, w7, xp_g.add(160)));
                    }
                    if T > 3 {
                        $dt3 = i32x4_add($dt3, dot32_i16x8(w4, w5, w6, w7, xp_g.add(224)));
                    }
                }};
            }

            do_row!(0, d0, e0, f0, h0);
            do_row!(1, d1, e1, f1, h1);
            do_row!(2, d2, e2, f2, h2);
            do_row!(3, d3, e3, f3, h3);

            let dots0 = f32x4_convert_i32x4(hsum4_i32x4(d0, d1, d2, d3));
            as0 = f32x4_relaxed_madd(dots0, w_scale_v, as0);
            az0 = f32x4_relaxed_madd(f32x4_splat(*gs_g), w_zero_v, az0);
            if T > 1 {
                let dots1 = f32x4_convert_i32x4(hsum4_i32x4(e0, e1, e2, e3));
                as1 = f32x4_relaxed_madd(dots1, w_scale_v, as1);
                az1 = f32x4_relaxed_madd(f32x4_splat(*gs_g.add(1)), w_zero_v, az1);
            }
            if T > 2 {
                let dots2 = f32x4_convert_i32x4(hsum4_i32x4(f0, f1, f2, f3));
                as2 = f32x4_relaxed_madd(dots2, w_scale_v, as2);
                az2 = f32x4_relaxed_madd(f32x4_splat(*gs_g.add(2)), w_zero_v, az2);
            }
            if T > 3 {
                let dots3 = f32x4_convert_i32x4(hsum4_i32x4(h0, h1, h2, h3));
                as3 = f32x4_relaxed_madd(dots3, w_scale_v, as3);
                az3 = f32x4_relaxed_madd(f32x4_splat(*gs_g.add(3)), w_zero_v, az3);
            }
        }
        v128_store(yp.cast(), f32x4_relaxed_madd(as0, f32x4_splat(*xsp), az0));
        if T > 1 {
            v128_store(yp.add(out_dim).cast(), f32x4_relaxed_madd(as1, f32x4_splat(*xsp.add(1)), az1));
        }
        if T > 2 {
            v128_store(yp.add(2 * out_dim).cast(), f32x4_relaxed_madd(as2, f32x4_splat(*xsp.add(2)), az2));
        }
        if T > 3 {
            v128_store(yp.add(3 * out_dim).cast(), f32x4_relaxed_madd(as3, f32x4_splat(*xsp.add(3)), az3));
        }
    }
}

#[inline(never)]
pub fn q4a_blk4_mat<const IN: usize>(
    w: &[u8],
    mat_off: usize,
    out_dim: usize,
    qt: &QuantTile,
    n: usize,
    y: &mut [f32],
) {
    const { assert!(IN % 64 == 0) };
    assert!(out_dim % 4 == 0 && n <= TILE && y.len() >= n * out_dim);
    let ng = IN / 64;
    let blk_bytes = ng * 144;
    let nb = out_dim >> 2;
    let w_base = w[mat_off..mat_off + nb * blk_bytes].as_ptr();
    let xp_base = qt.vals.as_ptr();
    let xsp_base = qt.scales.as_ptr();
    let xgs_base = qt.gsums.as_ptr();
    let y_base = y.as_mut_ptr();
    for rb in 0..nb {
        let r = rb * 4;
        // SAFETY: Release `assert!` and slice indexing verified `w`, `qt`, and `y` cover all `nb` 4-row blocks and `n <= TILE` tokens.
        unsafe {
            let blk = w_base.add(rb * blk_bytes);
            let rs_ptr = blk;
            let rz_ptr = blk.add(ng * 8);
            let rq_ptr = blk.add(ng * 16);
            let mut token = 0;
            while token < n {
                let rem = n - token;
                let xp = xp_base.add(token * 64);
                let xsp = xsp_base.add(token);
                let xgs = xgs_base.add(token);
                let yp = y_base.add(token * out_dim + r);
                if rem >= 4 {
                    q4a_blk4_tile::<IN, 4>(rs_ptr, rz_ptr, rq_ptr, xp, xsp, xgs, out_dim, yp);
                    token += 4;
                } else {
                    match rem {
                        1 => q4a_blk4_tile::<IN, 1>(rs_ptr, rz_ptr, rq_ptr, xp, xsp, xgs, out_dim, yp),
                        2 => q4a_blk4_tile::<IN, 2>(rs_ptr, rz_ptr, rq_ptr, xp, xsp, xgs, out_dim, yp),
                        _ => q4a_blk4_tile::<IN, 3>(rs_ptr, rz_ptr, rq_ptr, xp, xsp, xgs, out_dim, yp),
                    }
                    break;
                }
            }
        }
    }
}

/// Symmetric 12-bit (group 64) matmul + bias with exact FP32 activations (`Q12_G64`), 4-token tiled.
/// Supports slicing a contiguous row range `[row_off..row_off + out_dim]` out of `total_rows`.
#[inline(never)]
pub fn q12_g64_mat_bias(
    w: &[u8],
    mat_off: usize,
    b_off: usize,
    in_dim: usize,
    total_rows: usize,
    row_off: usize,
    out_dim: usize,
    x: &[f32],
    n: usize,
    y: &mut [f32],
    add: bool,
) {
    assert!(
        in_dim % 64 == 0
            && row_off + out_dim <= total_rows
            && x.len() >= n * in_dim
            && y.len() >= n * out_dim
            && w.len() >= mat_off + q12_g64_bytes(total_rows, in_dim)
            && w.len() >= b_off + (row_off + out_dim) * 4
    );
    let ng = in_dim / 64;
    let s_total = total_rows * ng * 2;
    let lo_total = total_rows * ng * 64;
    let mask_0f = u8x16_splat(0x0F);
    let bias_2048 = i32x4_splat(2048);

    // SAFETY: Release `assert!` verified all weight, bias, input, and output bounds.
    unsafe {
        let s_base = w.as_ptr().add(mat_off);
        let lo_base = s_base.add(s_total);
        let hi_base = lo_base.add(lo_total);
        let b_base = w.as_ptr().add(b_off + row_off * 4);
        let xp = x.as_ptr();
        let yp = y.as_mut_ptr();

        for r in 0..out_dim {
            let gr = row_off + r;
            let bias = f32::from_le_bytes(*(b_base.add(r * 4) as *const [u8; 4]));
            let r_s = s_base.add(gr * ng * 2);
            let r_lo = lo_base.add(gr * ng * 64);
            let r_hi = hi_base.add(gr * ng * 32);

            let mut t0 = 0usize;
            while t0 + 8 <= n {
                let x0 = xp.add(t0 * in_dim);
                let x1 = xp.add((t0 + 1) * in_dim);
                let x2 = xp.add((t0 + 2) * in_dim);
                let x3 = xp.add((t0 + 3) * in_dim);
                let x4 = xp.add((t0 + 4) * in_dim);
                let x5 = xp.add((t0 + 5) * in_dim);
                let x6 = xp.add((t0 + 6) * in_dim);
                let x7 = xp.add((t0 + 7) * in_dim);
                let mut tot03 = f32x4_splat(bias);
                let mut tot47 = f32x4_splat(bias);
                for g in 0..ng {
                    let scale_v = f32x4_splat(f16_scale_to_f32(u16::from_le_bytes(*(r_s.add(g * 2) as *const [u8; 2]))));
                    let lp = r_lo.add(g * 64);
                    let hp = r_hi.add(g * 32);
                    let g_off = g * 64;
                    let xg0 = x0.add(g_off);
                    let xg1 = x1.add(g_off);
                    let xg2 = x2.add(g_off);
                    let xg3 = x3.add(g_off);
                    let xg4 = x4.add(g_off);
                    let xg5 = x5.add(g_off);
                    let xg6 = x6.add(g_off);
                    let xg7 = x7.add(g_off);

                    let h01 = v128_load(hp.cast());
                    let h23 = v128_load(hp.add(16).cast());
                    let h0 = v128_and(h01, mask_0f);
                    let h1 = u8x16_shr(h01, 4);
                    let h2 = v128_and(h23, mask_0f);
                    let h3 = u8x16_shr(h23, 4);

                    let mut a0 = f32x4_splat(0.0);
                    let mut a1 = f32x4_splat(0.0);
                    let mut a2 = f32x4_splat(0.0);
                    let mut a3 = f32x4_splat(0.0);
                    let mut a4 = f32x4_splat(0.0);
                    let mut a5 = f32x4_splat(0.0);
                    let mut a6 = f32x4_splat(0.0);
                    let mut a7 = f32x4_splat(0.0);
                    macro_rules! madd8 {
                        ($qv:expr, $off:expr) => {{
                            let qv = $qv;
                            a0 = f32x4_relaxed_madd(qv, v128_load(xg0.add($off).cast()), a0);
                            a1 = f32x4_relaxed_madd(qv, v128_load(xg1.add($off).cast()), a1);
                            a2 = f32x4_relaxed_madd(qv, v128_load(xg2.add($off).cast()), a2);
                            a3 = f32x4_relaxed_madd(qv, v128_load(xg3.add($off).cast()), a3);
                            a4 = f32x4_relaxed_madd(qv, v128_load(xg4.add($off).cast()), a4);
                            a5 = f32x4_relaxed_madd(qv, v128_load(xg5.add($off).cast()), a5);
                            a6 = f32x4_relaxed_madd(qv, v128_load(xg6.add($off).cast()), a6);
                            a7 = f32x4_relaxed_madd(qv, v128_load(xg7.add($off).cast()), a7);
                        }};
                    }
                    macro_rules! blk16_8t {
                        ($lo_off:expr, $hv:ident) => {{
                            let lv = v128_load(lp.add($lo_off).cast());
                            let u0 = v128_or(u16x8_extend_low_u8x16(lv), i16x8_shl(u16x8_extend_low_u8x16($hv), 8));
                            let u1 = v128_or(u16x8_extend_high_u8x16(lv), i16x8_shl(u16x8_extend_high_u8x16($hv), 8));
                            madd8!(f32x4_convert_i32x4(i32x4_sub(u32x4_extend_low_u16x8(u0), bias_2048)), $lo_off);
                            madd8!(f32x4_convert_i32x4(i32x4_sub(u32x4_extend_high_u16x8(u0), bias_2048)), $lo_off + 4);
                            madd8!(f32x4_convert_i32x4(i32x4_sub(u32x4_extend_low_u16x8(u1), bias_2048)), $lo_off + 8);
                            madd8!(f32x4_convert_i32x4(i32x4_sub(u32x4_extend_high_u16x8(u1), bias_2048)), $lo_off + 12);
                        }};
                    }
                    blk16_8t!(0, h0);
                    blk16_8t!(16, h1);
                    blk16_8t!(32, h2);
                    blk16_8t!(48, h3);

                    tot03 = f32x4_relaxed_madd(hsum4_f32x4(a0, a1, a2, a3), scale_v, tot03);
                    tot47 = f32x4_relaxed_madd(hsum4_f32x4(a4, a5, a6, a7), scale_v, tot47);
                }
                if add {
                    *yp.add(t0 * out_dim + r) += f32x4_extract_lane::<0>(tot03);
                    *yp.add((t0 + 1) * out_dim + r) += f32x4_extract_lane::<1>(tot03);
                    *yp.add((t0 + 2) * out_dim + r) += f32x4_extract_lane::<2>(tot03);
                    *yp.add((t0 + 3) * out_dim + r) += f32x4_extract_lane::<3>(tot03);
                    *yp.add((t0 + 4) * out_dim + r) += f32x4_extract_lane::<0>(tot47);
                    *yp.add((t0 + 5) * out_dim + r) += f32x4_extract_lane::<1>(tot47);
                    *yp.add((t0 + 6) * out_dim + r) += f32x4_extract_lane::<2>(tot47);
                    *yp.add((t0 + 7) * out_dim + r) += f32x4_extract_lane::<3>(tot47);
                } else {
                    *yp.add(t0 * out_dim + r) = f32x4_extract_lane::<0>(tot03);
                    *yp.add((t0 + 1) * out_dim + r) = f32x4_extract_lane::<1>(tot03);
                    *yp.add((t0 + 2) * out_dim + r) = f32x4_extract_lane::<2>(tot03);
                    *yp.add((t0 + 3) * out_dim + r) = f32x4_extract_lane::<3>(tot03);
                    *yp.add((t0 + 4) * out_dim + r) = f32x4_extract_lane::<0>(tot47);
                    *yp.add((t0 + 5) * out_dim + r) = f32x4_extract_lane::<1>(tot47);
                    *yp.add((t0 + 6) * out_dim + r) = f32x4_extract_lane::<2>(tot47);
                    *yp.add((t0 + 7) * out_dim + r) = f32x4_extract_lane::<3>(tot47);
                }
                t0 += 8;
            }
            while t0 + 4 <= n {
                let x0 = xp.add(t0 * in_dim);
                let x1 = xp.add((t0 + 1) * in_dim);
                let x2 = xp.add((t0 + 2) * in_dim);
                let x3 = xp.add((t0 + 3) * in_dim);
                let mut tot0 = bias;
                let mut tot1 = bias;
                let mut tot2 = bias;
                let mut tot3 = bias;
                for g in 0..ng {
                    let scale = f16_scale_to_f32(u16::from_le_bytes(*(r_s.add(g * 2) as *const [u8; 2])));
                    let lp = r_lo.add(g * 64);
                    let hp = r_hi.add(g * 32);
                    let g_off = g * 64;
                    let xg0 = x0.add(g_off);
                    let xg1 = x1.add(g_off);
                    let xg2 = x2.add(g_off);
                    let xg3 = x3.add(g_off);

                    let h01 = v128_load(hp.cast());
                    let h23 = v128_load(hp.add(16).cast());
                    let h0 = v128_and(h01, mask_0f);
                    let h1 = u8x16_shr(h01, 4);
                    let h2 = v128_and(h23, mask_0f);
                    let h3 = u8x16_shr(h23, 4);

                    let mut a0 = f32x4_splat(0.0);
                    let mut a1 = f32x4_splat(0.0);
                    let mut a2 = f32x4_splat(0.0);
                    let mut a3 = f32x4_splat(0.0);
                    macro_rules! blk16_4t {
                        ($lo_off:expr, $hv:ident) => {{
                            let lv = v128_load(lp.add($lo_off).cast());
                            let u0 = v128_or(u16x8_extend_low_u8x16(lv), i16x8_shl(u16x8_extend_low_u8x16($hv), 8));
                            let u1 = v128_or(u16x8_extend_high_u8x16(lv), i16x8_shl(u16x8_extend_high_u8x16($hv), 8));
                            let q0 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_low_u16x8(u0), bias_2048));
                            let q1 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_high_u16x8(u0), bias_2048));
                            let q2 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_low_u16x8(u1), bias_2048));
                            let q3 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_high_u16x8(u1), bias_2048));
                            a0 = f32x4_relaxed_madd(q0, v128_load(xg0.add($lo_off).cast()), a0);
                            a0 = f32x4_relaxed_madd(q1, v128_load(xg0.add($lo_off + 4).cast()), a0);
                            a0 = f32x4_relaxed_madd(q2, v128_load(xg0.add($lo_off + 8).cast()), a0);
                            a0 = f32x4_relaxed_madd(q3, v128_load(xg0.add($lo_off + 12).cast()), a0);
                            a1 = f32x4_relaxed_madd(q0, v128_load(xg1.add($lo_off).cast()), a1);
                            a1 = f32x4_relaxed_madd(q1, v128_load(xg1.add($lo_off + 4).cast()), a1);
                            a1 = f32x4_relaxed_madd(q2, v128_load(xg1.add($lo_off + 8).cast()), a1);
                            a1 = f32x4_relaxed_madd(q3, v128_load(xg1.add($lo_off + 12).cast()), a1);
                            a2 = f32x4_relaxed_madd(q0, v128_load(xg2.add($lo_off).cast()), a2);
                            a2 = f32x4_relaxed_madd(q1, v128_load(xg2.add($lo_off + 4).cast()), a2);
                            a2 = f32x4_relaxed_madd(q2, v128_load(xg2.add($lo_off + 8).cast()), a2);
                            a2 = f32x4_relaxed_madd(q3, v128_load(xg2.add($lo_off + 12).cast()), a2);
                            a3 = f32x4_relaxed_madd(q0, v128_load(xg3.add($lo_off).cast()), a3);
                            a3 = f32x4_relaxed_madd(q1, v128_load(xg3.add($lo_off + 4).cast()), a3);
                            a3 = f32x4_relaxed_madd(q2, v128_load(xg3.add($lo_off + 8).cast()), a3);
                            a3 = f32x4_relaxed_madd(q3, v128_load(xg3.add($lo_off + 12).cast()), a3);
                        }};
                    }
                    blk16_4t!(0, h0);
                    blk16_4t!(16, h1);
                    blk16_4t!(32, h2);
                    blk16_4t!(48, h3);

                    let sums = hsum4_f32x4(a0, a1, a2, a3);
                    let scaled = f32x4_mul(sums, f32x4_splat(scale));
                    tot0 += f32x4_extract_lane::<0>(scaled);
                    tot1 += f32x4_extract_lane::<1>(scaled);
                    tot2 += f32x4_extract_lane::<2>(scaled);
                    tot3 += f32x4_extract_lane::<3>(scaled);
                }
                if add {
                    *yp.add(t0 * out_dim + r) += tot0;
                    *yp.add((t0 + 1) * out_dim + r) += tot1;
                    *yp.add((t0 + 2) * out_dim + r) += tot2;
                    *yp.add((t0 + 3) * out_dim + r) += tot3;
                } else {
                    *yp.add(t0 * out_dim + r) = tot0;
                    *yp.add((t0 + 1) * out_dim + r) = tot1;
                    *yp.add((t0 + 2) * out_dim + r) = tot2;
                    *yp.add((t0 + 3) * out_dim + r) = tot3;
                }
                t0 += 4;
            }
            for t in t0..n {
                let xt = xp.add(t * in_dim);
                let mut total = bias;
                for g in 0..ng {
                    let scale = f16_scale_to_f32(u16::from_le_bytes(*(r_s.add(g * 2) as *const [u8; 2])));
                    let lp = r_lo.add(g * 64);
                    let hp = r_hi.add(g * 32);
                    let xg = xt.add(g * 64);

                    let h01 = v128_load(hp.cast());
                    let h23 = v128_load(hp.add(16).cast());
                    let h0 = v128_and(h01, mask_0f);
                    let h1 = u8x16_shr(h01, 4);
                    let h2 = v128_and(h23, mask_0f);
                    let h3 = u8x16_shr(h23, 4);

                    let mut gacc0 = f32x4_splat(0.0);
                    let mut gacc1 = f32x4_splat(0.0);
                    macro_rules! blk16 {
                        ($lo_off:expr, $hv:ident) => {{
                            let lv = v128_load(lp.add($lo_off).cast());
                            let u0 = v128_or(u16x8_extend_low_u8x16(lv), i16x8_shl(u16x8_extend_low_u8x16($hv), 8));
                            let u1 = v128_or(u16x8_extend_high_u8x16(lv), i16x8_shl(u16x8_extend_high_u8x16($hv), 8));
                            let q0 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_low_u16x8(u0), bias_2048));
                            let q1 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_high_u16x8(u0), bias_2048));
                            let q2 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_low_u16x8(u1), bias_2048));
                            let q3 = f32x4_convert_i32x4(i32x4_sub(u32x4_extend_high_u16x8(u1), bias_2048));
                            gacc0 = f32x4_relaxed_madd(q0, v128_load(xg.add($lo_off).cast()), gacc0);
                            gacc1 = f32x4_relaxed_madd(q1, v128_load(xg.add($lo_off + 4).cast()), gacc1);
                            gacc0 = f32x4_relaxed_madd(q2, v128_load(xg.add($lo_off + 8).cast()), gacc0);
                            gacc1 = f32x4_relaxed_madd(q3, v128_load(xg.add($lo_off + 12).cast()), gacc1);
                        }};
                    }
                    blk16!(0, h0);
                    blk16!(16, h1);
                    blk16!(32, h2);
                    blk16!(48, h3);

                    let gs = f32x4_add(gacc0, gacc1);
                    let gsum = (f32x4_extract_lane::<0>(gs) + f32x4_extract_lane::<1>(gs))
                        + (f32x4_extract_lane::<2>(gs) + f32x4_extract_lane::<3>(gs));
                    total += gsum * scale;
                }
                let dst = yp.add(t * out_dim + r);
                if add {
                    *dst += total;
                } else {
                    *dst = total;
                }
            }
        }
    }
}

#[inline(always)]
fn prep_and_mat_1w<const IN: usize>(
    w: &[u8],
    mat: MatDesc,
    out_dim: usize,
    qt: &mut QuantTile,
    x: &[f32],
    n: usize,
    y: &mut [f32],
    use_fwht64: bool,
) {
    if mat.fmt == FMT_Q4A {
        prepare_qt_i8_1w(qt, IN, x, n, use_fwht64);
        q4a_blk4_i8_mat::<IN>(w, mat.off, out_dim, qt, n, y);
    } else {
        prepare_qt_1w(qt, IN, x, n, use_fwht64);
        mat_prepared_1w::<IN>(w, mat, out_dim, qt, n, y);
    }
}

#[inline(always)]
fn mat_prepared_1w<const IN: usize>(
    w: &[u8],
    mat: MatDesc,
    out_dim: usize,
    qt: &QuantTile,
    n: usize,
    y: &mut [f32],
) {
    match mat.fmt {
        FMT_Q8 => q8_mat_prepared::<IN>(w, mat.off, out_dim, qt, n, y),
        FMT_Q6 => q6_mat_prepared(w, mat.off, IN, out_dim, qt, n, y),
        FMT_Q4A => q4a_blk4_mat::<IN>(w, mat.off, out_dim, qt, n, y),
        _ => panic!("unsupported prepared matrix format {}", mat.fmt),
    }
}

#[inline(always)]
fn out_mat_bias_1w(
    w: &[u8],
    mat: MatDesc,
    b_off: usize,
    in_dim: usize,
    total_rows: usize,
    row_off: usize,
    out_dim: usize,
    x: &[f32],
    n: usize,
    y: &mut [f32],
    add: bool,
) {
    match mat.fmt {
        FMT_FP16 => fp16_mat_bias(
            w,
            mat.off + row_off * in_dim * 2,
            b_off + row_off * 4,
            in_dim,
            out_dim,
            x,
            n,
            y,
            add,
        ),
        FMT_Q12 => q12_g64_mat_bias(w, mat.off, b_off, in_dim, total_rows, row_off, out_dim, x, n, y, add),
        _ => panic!("unsupported output matrix format {}", mat.fmt),
    }
}

#[inline(never)]
pub fn run_front_stage_1w(
    w: &[u8],
    plan: &WeightPlan,
    n_rows: usize,
    n_targets: usize,
    ctx_len: usize,
    horizon: usize,
    has_text: bool,
    ctx_buf: &[f32],
    fut_cov_buf: &[f32],
    text_embeds_buf: &[f32],
    text_counts: &[u32],
    row_tags: &[i32],
    scale_hints: &[f32],
    meta: &mut RunMeta,
    s: &mut Scratch,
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
    meta.horizon = horizon;
    meta.num_text_tokens = num_text_tokens;
    meta.num_ctx_patches = c;
    meta.num_out_patches = f;
    meta.total_tokens = total_tokens;
    meta.has_agg = false;
    meta.attn_mask[..n_rows * total_tokens].fill(0);
    meta.ctx_mask[..n_rows * c].fill(0);
    meta.fut_cov_mask[..n_targets * horizon].fill(0);

    let mut sentinel = [0.0f32; D];
    let mut reg_tok = [0.0f32; D];
    for j in 0..D {
        sentinel[j] = read_f32_le(w, plan.text_sentinel + j * 4);
        reg_tok[j] = read_f32_le(w, plan.reg + j * 4);
    }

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

    let pad = c * PATCH - ctx_len;
    let mut patches = vec![0.0f32; TILE * IN_WIDTH];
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
                    sum += f64::from(v);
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
                        let d = f64::from(v) - f64::from(m);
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
            if !loc_v.is_finite() {
                loc_v = 0.0;
            }
            (loc_v, sc_v)
        };
        meta.loc[r] = loc;
        meta.scale[r] = scale;

        let row_st = &mut s.state[r * total_tokens * D..(r + 1) * total_tokens * D];

        // Context patches
        let mut p_base = 0;
        while p_base < c {
            let ch = (c - p_base).min(TILE);
            patches[..ch * IN_WIDTH].fill(0.0);
            for lp in 0..ch {
                let p = p_base + lp;
                let mut any_obs = false;
                for j in 0..PATCH {
                    let t_idx = p * PATCH + j;
                    let off = lp * IN_WIDTH + j;
                    patches[off] = ((t_idx as f32) - ((c * PATCH) as f32)) / TIME_ENC_SCALE;
                    if t_idx >= pad {
                        let v = row_ctx[t_idx - pad];
                        if v.is_finite() {
                            any_obs = true;
                            let z = (v - loc) / scale;
                            patches[off + PATCH] = if skip { z } else { z.asinh() };
                            patches[off + 2 * PATCH] = 1.0;
                        }
                    }
                }
                if any_obs && p < first_obs_group {
                    first_obs_group = p;
                }
                meta.attn_mask[r * total_tokens + num_text_tokens + p] = u8::from(any_obs);
                meta.ctx_mask[r * c + p] = u8::from(any_obs);
            }
            let dst_off = (num_text_tokens + p_base) * D;
            fp16_mat_bias(w, plan.in_hid_w, plan.in_hid_b, IN_WIDTH, FF, &patches[..ch * IN_WIDTH], ch, &mut s.ff_hid[..ch * FF], false);
            silu_inplace(&mut s.ff_hid[..ch * FF]);
            prep_and_mat_1w::<FF>(w, plan.in_out_w, D, &mut s.qt, &s.ff_hid[..ch * FF], ch, &mut row_st[dst_off..dst_off + ch * D], plan.use_fwht64);
            add_bias_bytes(&mut row_st[dst_off..dst_off + ch * D], ch, D, w, plan.in_out_b);
            fp16_mat_bias(w, plan.in_res_w, plan.in_res_b, IN_WIDTH, D, &patches[..ch * IN_WIDTH], ch, &mut row_st[dst_off..dst_off + ch * D], true);
            p_base += ch;
        }

        // [REG]
        row_st[(num_text_tokens + c) * D..(num_text_tokens + c + 1) * D].copy_from_slice(&reg_tok);
        meta.attn_mask[r * total_tokens + num_text_tokens + c] = 1;

        // Future patches
        let row_fut = &fut_cov_buf[r * horizon..(r + 1) * horizon];
        let mut f_base = 0;
        while f_base < f {
            let ch = (f - f_base).min(TILE);
            patches[..ch * IN_WIDTH].fill(0.0);
            for lp in 0..ch {
                let p = f_base + lp;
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
                meta.attn_mask[r * total_tokens + num_text_tokens + c + 1 + p] = 1;
            }
            let dst_off = (num_text_tokens + c + 1 + f_base) * D;
            fp16_mat_bias(w, plan.in_hid_w, plan.in_hid_b, IN_WIDTH, FF, &patches[..ch * IN_WIDTH], ch, &mut s.ff_hid[..ch * FF], false);
            silu_inplace(&mut s.ff_hid[..ch * FF]);
            prep_and_mat_1w::<FF>(w, plan.in_out_w, D, &mut s.qt, &s.ff_hid[..ch * FF], ch, &mut row_st[dst_off..dst_off + ch * D], plan.use_fwht64);
            add_bias_bytes(&mut row_st[dst_off..dst_off + ch * D], ch, D, w, plan.in_out_b);
            fp16_mat_bias(w, plan.in_res_w, plan.in_res_b, IN_WIDTH, D, &patches[..ch * IN_WIDTH], ch, &mut row_st[dst_off..dst_off + ch * D], true);
            f_base += ch;
        }

        // Slot 0: task sentinel
        row_st[..D].copy_from_slice(&sentinel);
        meta.attn_mask[r * total_tokens] = 1;

        // Text slots 1..1+max_text_slots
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
                let tag_off = plan.text_tags + (tag as usize) * TEXT_EMBED_DIM * 4;
                for j in 0..TEXT_EMBED_DIM {
                    s.k[tag_slot * TEXT_EMBED_DIM + j] = read_f32_le(w, tag_off + j * 4);
                }
            }
            let total_filled = cnt + usize::from(has_tag);
            if total_filled > 0 {
                let mut st_i = 0;
                while st_i < total_filled {
                    let ch = (total_filled - st_i).min(TILE);
                    s.qt.prepare(TEXT_EMBED_DIM, &s.k[st_i * TEXT_EMBED_DIM..(st_i + ch) * TEXT_EMBED_DIM], ch);
                    mat_prepared_1w::<TEXT_EMBED_DIM>(w, plan.text_proj_hid_w, FF, &s.qt, ch, &mut s.ff_hid[..ch * FF]);
                    add_bias_bytes(&mut s.ff_hid[..ch * FF], ch, FF, w, plan.text_proj_hid_b);
                    silu_inplace(&mut s.ff_hid[..ch * FF]);
                    mat_prepared_1w::<TEXT_EMBED_DIM>(w, plan.text_proj_res_w, D, &s.qt, ch, &mut s.tmp[..ch * D]);
                    add_bias_bytes(&mut s.tmp[..ch * D], ch, D, w, plan.text_proj_res_b);
                    prepare_qt_1w(&mut s.qt, FF, &s.ff_hid[..ch * FF], ch, plan.use_fwht64);
                    let dst = &mut row_st[(1 + st_i) * D..(1 + st_i + ch) * D];
                    mat_prepared_1w::<FF>(w, plan.text_proj_out_w, D, &s.qt, ch, dst);
                    add_bias_bytes(dst, ch, D, w, plan.text_proj_out_b);
                    add_slice(dst, &s.tmp[..ch * D]);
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
                for k in 0..max_text_slots {
                    row_st[(1 + k) * D..(2 + k) * D].copy_from_slice(&sentinel);
                    meta.attn_mask[r * total_tokens + 1 + k] = u8::from(k == 0);
                }
            }
        }

        // FrameToken at slot `num_text_tokens - 1`
        let frame_slot = num_text_tokens - 1;
        meta.attn_mask[r * total_tokens + frame_slot] = 1;
        if skip {
            row_st[frame_slot * D..(frame_slot + 1) * D].fill(0.0);
        } else {
            let mut f_in = [0.0f32; FRAME_IN];
            compute_frame_features(row_ctx, loc, scale, &mut f_in, &mut s.sort_buf);
            fp16_mat_bias(w, plan.frame_hid_w, plan.frame_hid_b, FRAME_IN, FF, &f_in, 1, &mut s.ff_hid[..FF], false);
            silu_inplace(&mut s.ff_hid[..FF]);
            prepare_qt_1w(&mut s.qt, FF, &s.ff_hid[..FF], 1, plan.use_fwht64);
            mat_prepared_1w::<FF>(w, plan.frame_out_w, D, &s.qt, 1, &mut row_st[frame_slot * D..(frame_slot + 1) * D]);
            add_bias_bytes(&mut row_st[frame_slot * D..(frame_slot + 1) * D], 1, D, w, plan.frame_out_b);
            fp16_mat_bias(w, plan.frame_res_w, plan.frame_res_b, FRAME_IN, D, &f_in, 1, &mut row_st[frame_slot * D..(frame_slot + 1) * D], true);
        }
    }

    // Group anchor position_id = first_observed_patch - 1 (can be -1)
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

#[inline(never)]
pub fn run_encoder_layers_1w(w: &[u8], plan: &WeightPlan, meta: &RunMeta, s: &mut Scratch) {
    let n_rows = meta.n_rows;
    let total_tokens = meta.total_tokens;
    let f_start = meta.num_text_tokens + meta.num_ctx_patches + 1;
    let f_len = meta.num_out_patches;

    let mut cur_tokens = total_tokens;
    for li in 0..NUM_LAYERS {
        let lp = &plan.layers[li];
        let is_very_last = li + 1 == NUM_LAYERS;
        let q_start = if is_very_last { f_start } else { 0 };
        let n_out = if is_very_last { f_len } else { cur_tokens };
        let n_rows_out = if is_very_last { meta.n_targets } else { n_rows };

        // 1. TimeSelfAttention
        for r in 0..n_rows_out {
            let row_off = r * cur_tokens * D;
            let row_mask = &meta.attn_mask[r * total_tokens..(r + 1) * total_tokens];
            let mut n_active = 0usize;
            for k in 0..cur_tokens {
                n_active += usize::from(row_mask[k] != 0);
            }
            if n_active == 0 {
                continue;
            }
            let mut n_kept = 0u32;
            for t in 0..(total_tokens - f_len) {
                if row_mask[t] != 0 {
                    n_kept += 1;
                }
            }
            let logn_base = 1.0 + ((n_kept.max(1) as f32) / LOGN_REF_TIME).ln() / LOGN_REF_TIME.ln();
            let head_stride = n_active * HEAD_DIM;

            let single_pass_qkv = !is_very_last
                && cur_tokens <= TILE
                && lp.time_q.fmt == FMT_Q4A
                && lp.time_k.fmt == FMT_Q4A
                && lp.time_v.fmt == FMT_Q4A;
            let mut active_idx = 0usize;
            let mut t = 0;
            while t < cur_tokens {
                let chunk = (cur_tokens - t).min(TILE);
                let kv_i8 = lp.time_k.fmt == FMT_Q4A && lp.time_v.fmt == FMT_Q4A;
                rms_norm_rows::<D>(
                    w,
                    lp.time_norm,
                    &s.state[row_off + t * D..row_off + (t + chunk) * D],
                    chunk,
                    &mut s.norm[..chunk * D],
                );
                if kv_i8 {
                    prepare_qt_i8_1w(&mut s.qt, D, &s.norm[..chunk * D], chunk, plan.use_fwht64);
                    q4a_blk4_i8_mat::<D>(w, lp.time_k.off, D, &s.qt, chunk, &mut s.tmp[..chunk * D]);
                } else {
                    prepare_qt_1w(&mut s.qt, D, &s.norm[..chunk * D], chunk, plan.use_fwht64);
                    mat_prepared_1w::<D>(w, lp.time_k, D, &s.qt, chunk, &mut s.tmp[..chunk * D]);
                }
                let mut k_idx = active_idx;
                for local in 0..chunk {
                    let ki = t + local;
                    if row_mask[ki] == 0 {
                        continue;
                    }
                    let tok = &mut s.tmp[local * D..(local + 1) * D];
                    for h in 0..HEADS {
                        rms_norm_inplace_head(w, lp.time_knorm, &mut tok[h * HEAD_DIM..(h + 1) * HEAD_DIM], 1.0);
                    }
                    apply_time_rope_token(tok, meta.pos_ids[ki], &s.rope_cos, &s.rope_sin, &s.speeds);
                    for h in 0..HEADS {
                        let dst_off = h * head_stride + k_idx * HEAD_DIM;
                        s.k[dst_off..dst_off + HEAD_DIM].copy_from_slice(&tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                    }
                    k_idx += 1;
                }
                if kv_i8 {
                    q4a_blk4_i8_mat::<D>(w, lp.time_v.off, D, &s.qt, chunk, &mut s.tmp[..chunk * D]);
                } else {
                    mat_prepared_1w::<D>(w, lp.time_v, D, &s.qt, chunk, &mut s.tmp[..chunk * D]);
                }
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
                if single_pass_qkv {
                    q4a_blk4_i8_mat::<D>(w, lp.time_q.off, D, &s.qt, chunk, &mut s.q_buf[..chunk * D]);
                }
                active_idx = k_idx;
                t += chunk;
            }

            let mut qi_base = 0;
            while qi_base < n_out {
                let ch = (n_out - qi_base).min(TILE);
                let src_tok = q_start + qi_base;
                if !single_pass_qkv {
                    rms_norm_rows::<D>(
                        w,
                        lp.time_norm,
                        &s.state[row_off + src_tok * D..row_off + (src_tok + ch) * D],
                        ch,
                        &mut s.norm[..ch * D],
                    );
                    prep_and_mat_1w::<D>(w, lp.time_q, D, &mut s.qt, &s.norm[..ch * D], ch, &mut s.q_buf[..ch * D], plan.use_fwht64);
                }
                for qi in 0..ch {
                    let tok = &mut s.q_buf[qi * D..(qi + 1) * D];
                    for h in 0..HEADS {
                        let gain = read_f32_le(w, lp.time_logn + h * 4);
                        rms_norm_inplace_head(w, lp.time_qnorm, &mut tok[h * HEAD_DIM..(h + 1) * HEAD_DIM], logn_base * gain);
                    }
                    apply_time_rope_token(tok, meta.pos_ids[src_tok + qi], &s.rope_cos, &s.rope_sin, &s.speeds);
                }
                sdpa_heads_hm_inplace(&mut s.q_buf[..ch * D], &s.k, &s.v, ch, n_active, &mut s.scores);
                prep_and_mat_1w::<D>(w, lp.time_o, D, &mut s.qt, &s.q_buf[..ch * D], ch, &mut s.tmp[..ch * D], plan.use_fwht64);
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
        cur_tokens = n_out;

        // 2. GroupSelfAttention
        if n_rows == 1 {
            let mut t = 0;
            while t < cur_tokens {
                let ch = (cur_tokens - t).min(TILE);
                rms_norm_rows::<D>(w, lp.grp_norm, &s.state[t * D..(t + ch) * D], ch, &mut s.norm[..ch * D]);
                prep_and_mat_1w::<D>(w, lp.grp_v, D, &mut s.qt, &s.norm[..ch * D], ch, &mut s.tmp[..ch * D], plan.use_fwht64);
                prep_and_mat_1w::<D>(w, lp.grp_o, D, &mut s.qt, &s.tmp[..ch * D], ch, &mut s.norm[..ch * D], plan.use_fwht64);
                add_slice(&mut s.state[t * D..(t + ch) * D], &s.norm[..ch * D]);
                t += ch;
            }
        } else {
            if !is_very_last {
                compute_series_phase(
                    w,
                    lp.grp_phase,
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
            let pos_per_batch = (TILE / n_rows).max(1);
            let mut pos_base = 0;
            while pos_base < cur_tokens {
                let b_pos = (cur_tokens - pos_base).min(pos_per_batch);
                let b_tok = b_pos * n_rows;
                let mut pos_idx = [0usize; TILE];
                for p in 0..b_pos {
                    let pos = pos_base + p;
                    pos_idx[p] = pos;
                    for r in 0..n_rows {
                        let src = (r * cur_tokens + pos) * D;
                        let dst = (p * n_rows + r) * D;
                        s.tmp[dst..dst + D].copy_from_slice(&s.state[src..src + D]);
                    }
                }
                rms_norm_rows::<D>(w, lp.grp_norm, &s.tmp[..b_tok * D], b_tok, &mut s.norm[..b_tok * D]);
                if lp.grp_q.fmt == FMT_Q4A && lp.grp_k.fmt == FMT_Q4A && lp.grp_v.fmt == FMT_Q4A {
                    prepare_qt_i8_1w(&mut s.qt, D, &s.norm[..b_tok * D], b_tok, plan.use_fwht64);
                    q4a_blk4_i8_mat::<D>(w, lp.grp_q.off, D, &s.qt, b_tok, &mut s.q_buf[..b_tok * D]);
                    q4a_blk4_i8_mat::<D>(w, lp.grp_k.off, D, &s.qt, b_tok, &mut s.k[..b_tok * D]);
                    q4a_blk4_i8_mat::<D>(w, lp.grp_v.off, D, &s.qt, b_tok, &mut s.v[..b_tok * D]);
                } else {
                    prepare_qt_1w(&mut s.qt, D, &s.norm[..b_tok * D], b_tok, plan.use_fwht64);
                    mat_prepared_1w::<D>(w, lp.grp_q, D, &s.qt, b_tok, &mut s.q_buf[..b_tok * D]);
                    mat_prepared_1w::<D>(w, lp.grp_k, D, &s.qt, b_tok, &mut s.k[..b_tok * D]);
                    mat_prepared_1w::<D>(w, lp.grp_v, D, &s.qt, b_tok, &mut s.v[..b_tok * D]);
                }

                for p in 0..b_pos {
                    let pos = pos_idx[p];
                    let orig_pos = if is_very_last { f_start + pos } else { pos };
                    let mut n_act = 0usize;
                    let mut act_rows = [0usize; MAX_ROWS];
                    for r in 0..n_rows {
                        if meta.attn_mask[r * total_tokens + orig_pos] != 0 {
                            act_rows[n_act] = r;
                            n_act += 1;
                        }
                    }
                    if n_act == 0 {
                        s.q_buf[p * n_rows * D..(p + 1) * n_rows * D].fill(0.0);
                        continue;
                    }
                    let logn_base = 1.0 + ((n_act.max(1) as f32) / LOGN_REF_GROUP).ln() / LOGN_REF_GROUP.ln();
                    let base = p * n_rows * D;
                    for h in 0..HEADS {
                        let gain = read_f32_le(w, lp.grp_logn + h * 4);
                        for ai in 0..n_act {
                            let r = act_rows[ai];
                            let off = base + r * D + h * HEAD_DIM;
                            let ph_off = (r * HEADS + h) * (HEAD_DIM / 2);
                            let cos_h = &s.phase_cos[ph_off..ph_off + HEAD_DIM / 2];
                            let sin_h = &s.phase_sin[ph_off..ph_off + HEAD_DIM / 2];
                            rms_norm_inplace_head(w, lp.grp_qnorm, &mut s.q_buf[off..off + HEAD_DIM], logn_base * gain);
                            apply_rope_vecs(&mut s.q_buf[off..off + HEAD_DIM], cos_h, sin_h);
                            rms_norm_inplace_head(w, lp.grp_knorm, &mut s.k[off..off + HEAD_DIM], 1.0);
                            apply_rope_vecs(&mut s.k[off..off + HEAD_DIM], cos_h, sin_h);
                        }
                        for r in 0..n_rows {
                            let q_off = base + r * D + h * HEAD_DIM;
                            let mut max_s = f32::NEG_INFINITY;
                            for ai in 0..n_act {
                                let kr = act_rows[ai];
                                let k_off = base + kr * D + h * HEAD_DIM;
                                let sc = dot_simd::<HEAD_DIM>(
                                    s.q_buf[q_off..].as_ptr(),
                                    s.k[k_off..].as_ptr(),
                                );
                                s.scores[ai] = sc;
                                if sc > max_s {
                                    max_s = sc;
                                }
                            }
                            let mut sum_e = 0.0f32;
                            for ai in 0..n_act {
                                let e = (s.scores[ai] - max_s).exp();
                                s.scores[ai] = e;
                                sum_e += e;
                            }
                            let inv = if sum_e > 0.0 { sum_e.recip() } else { 0.0 };
                            let mut out_h = [0.0f32; HEAD_DIM];
                            for ai in 0..n_act {
                                let p_w = s.scores[ai] * inv;
                                let vr = act_rows[ai];
                                let v_off = base + vr * D + h * HEAD_DIM;
                                for d in 0..HEAD_DIM {
                                    out_h[d] += p_w * s.v[v_off + d];
                                }
                            }
                            s.q_buf[q_off..q_off + HEAD_DIM].copy_from_slice(&out_h);
                        }
                    }
                }
                prep_and_mat_1w::<D>(w, lp.grp_o, D, &mut s.qt, &s.q_buf[..b_tok * D], b_tok, &mut s.tmp[..b_tok * D], plan.use_fwht64);
                for p in 0..b_pos {
                    let pos = pos_idx[p];
                    for r in 0..n_rows_out {
                        let dst = (r * cur_tokens + pos) * D;
                        let src = (p * n_rows + r) * D;
                        add_slice(&mut s.state[dst..dst + D], &s.tmp[src..src + D]);
                    }
                }
                pos_base += b_pos;
            }
        }

        // 3. FeedForward (SiLU MLP)
        let ff_tokens = n_rows_out * cur_tokens;
        let mut t = 0;
        while t < ff_tokens {
            let ch = (ff_tokens - t).min(TILE);
            rms_norm_rows::<D>(w, lp.ff_norm, &s.state[t * D..(t + ch) * D], ch, &mut s.norm[..ch * D]);
            prep_and_mat_1w::<D>(w, lp.ff_wi, FF, &mut s.qt, &s.norm[..ch * D], ch, &mut s.ff_hid[..ch * FF], plan.use_fwht64);
            silu_inplace(&mut s.ff_hid[..ch * FF]);
            prep_and_mat_1w::<FF>(w, lp.ff_wo, D, &mut s.qt, &s.ff_hid[..ch * FF], ch, &mut s.tmp[..ch * D], plan.use_fwht64);
            add_slice(&mut s.state[t * D..(t + ch) * D], &s.tmp[..ch * D]);
            t += ch;
        }
    }
}

#[inline(never)]
pub fn run_back_stage_1w(
    w: &[u8],
    plan: &WeightPlan,
    meta: &RunMeta,
    s: &mut Scratch,
    q_lo: usize,
    q_hi: usize,
    result_out: &mut [f32],
    mut agg_handoff: Option<(&[u8], &mut Vec<u8>)>,
) {
    let f = meta.num_out_patches;
    let horizon = meta.horizon;
    let n_targets = meta.n_targets;
    let h_full = f * PATCH;
    let q_cnt = q_hi - q_lo + 1;
    let out_w = q_cnt * PATCH;
    let med_rel = MEDIAN_IDX - q_lo;
    let row_off = q_lo * PATCH;
    let mask_padded = (horizon + 3) & !3;

    if let Some((_, ref mut buf)) = agg_handoff {
        let per_target = 16 + mask_padded + 3 * Q * 4 + f * D * 4;
        buf.clear();
        buf.reserve(16 + n_targets * per_target);
        buf.extend_from_slice(b"C3AGG001");
        buf.extend_from_slice(&(n_targets as u32).to_le_bytes());
        buf.extend_from_slice(&(horizon as u32).to_le_bytes());
    }

    for r in 0..n_targets {
        rms_norm_rows::<D>(
            w,
            plan.final_norm,
            &s.state[r * f * D..(r + 1) * f * D],
            f,
            &mut s.v[..f * D],
        );

        let mut pt = 0;
        while pt < f {
            let ch = (f - pt).min(TILE);
            let fn_slice = &s.v[pt * D..(pt + ch) * D];
            prep_and_mat_1w::<D>(w, plan.out_hid_w, FF, &mut s.qt, fn_slice, ch, &mut s.ff_hid[..ch * FF], plan.use_fwht64);
            add_bias_silu_inplace(&mut s.ff_hid[..ch * FF], ch, FF, w, plan.out_hid_b);
            out_mat_bias_1w(
                w,
                plan.out_out_w,
                plan.out_out_b,
                FF,
                OUT_WIDTH,
                row_off,
                out_w,
                &s.ff_hid[..ch * FF],
                ch,
                &mut s.out_raw[pt * out_w..],
                false,
            );
            pt += ch;
        }
        out_mat_bias_1w(
            w,
            plan.out_res_w,
            plan.out_res_b,
            D,
            OUT_WIDTH,
            row_off,
            out_w,
            &s.v[..f * D],
            f,
            &mut s.out_raw[..f * out_w],
            true,
        );

        let norm_q = &mut s.k[..q_cnt * h_full];
        for p in 0..f {
            let raw_base = p * out_w;
            let dst_step_off = p * PATCH;
            // SAFETY: `s.out_raw` covers `f * out_w` and `norm_q` covers `q_cnt * h_full` with `PATCH == 16`.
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

        // If aggregation was requested, serialize compact `C3AGG001` record for the lazy `c3-small-agg` sidecar.
        if let Some((agg_mask, ref mut buf)) = agg_handoff {
            debug_assert!(q_lo == 0 && q_hi == Q - 1);
            let fut_cov_mask = &meta.fut_cov_mask[r * horizon..(r + 1) * horizon];
            let mut eff_mask = [0u8; MAX_HORIZON];
            let mut num_steps = 0u32;
            for t in 0..horizon {
                if agg_mask[t] != 0 && fut_cov_mask[t] == 0 {
                    eff_mask[t] = 1;
                    num_steps += 1;
                }
            }
            let ns_f = (num_steps.max(1)) as f32;
            let mut per_mean = [0.0f32; Q];
            let mut per_max = [0.0f32; Q];
            let mut per_min = [0.0f32; Q];
            for q in 0..Q {
                let nq_row = &norm_q[q * h_full..q * h_full + horizon];
                if num_steps == 0 {
                    per_mean[q] = 0.0;
                    per_max[q] = 0.0;
                    per_min[q] = 0.0;
                } else {
                    let mut sum_val = 0.0f64;
                    let mut mx = f32::NEG_INFINITY;
                    let mut mn = f32::INFINITY;
                    for t in 0..horizon {
                        if eff_mask[t] == 0 {
                            continue;
                        }
                        let x = nq_row[t];
                        let v = if skip { x } else { x.clamp(-80.0, 80.0).sinh() };
                        sum_val += v as f64;
                        if x > mx { mx = x; }
                        if x < mn { mn = x; }
                    }
                    let mean_v = (sum_val / (ns_f as f64)) as f32;
                    per_mean[q] = if skip { mean_v } else { mean_v.asinh() };
                    per_max[q] = mx;
                    per_min[q] = mn;
                }
            }
            buf.extend_from_slice(&loc.to_le_bytes());
            buf.extend_from_slice(&scale.to_le_bytes());
            buf.extend_from_slice(&num_steps.to_le_bytes());
            buf.extend_from_slice(&[u8::from(skip), 0, 0, 0]);
            buf.extend_from_slice(&eff_mask[..horizon]);
            for _ in horizon..mask_padded {
                buf.push(0);
            }
            for &v in &per_mean {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &per_max {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &per_min {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &s.v[..f * D] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }

        let dst = &mut result_out[r * Q * horizon..(r + 1) * Q * horizon];
        let scale_v = f32x4_splat(scale);
        let loc_v = f32x4_splat(loc);
        for q in q_lo..=q_hi {
            let rq = q - q_lo;
            let src_row = &norm_q[rq * h_full..rq * h_full + horizon];
            let dst_row = &mut dst[q * horizon..(q + 1) * horizon];
            let mut t = 0;
            if skip {
                // SAFETY: Loop guard `t + 4 <= horizon` keeps all 4-lane loads/stores within `src_row`/`dst_row`.
                unsafe {
                    while t + 4 <= horizon {
                        let v = v128_load(src_row.as_ptr().add(t).cast());
                        v128_store(dst_row.as_mut_ptr().add(t).cast(), f32x4_relaxed_madd(v, scale_v, loc_v));
                        t += 4;
                    }
                }
                while t < horizon {
                    dst_row[t] = src_row[t] * scale + loc;
                    t += 1;
                }
            } else {
                // SAFETY: Loop guard `t + 4 <= horizon` keeps all 4-lane loads/stores within `src_row`/`dst_row`.
                unsafe {
                    while t + 4 <= horizon {
                        let v = sinh_x4(v128_load(src_row.as_ptr().add(t).cast()));
                        v128_store(dst_row.as_mut_ptr().add(t).cast(), f32x4_relaxed_madd(v, scale_v, loc_v));
                        t += 4;
                    }
                }
                while t < horizon {
                    dst_row[t] = src_row[t].sinh() * scale + loc;
                    t += 1;
                }
            }
        }
    }
}
