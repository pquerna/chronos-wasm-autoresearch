//! Standalone `c3-small-agg` sidecar (`VARIANT_ID = 5`, `EXPECTED_BYTES = 23_607_112`):
//! loads only the `22.30M`-parameter Q8 aggregation head via R2 byte-range request from the
//! combined `c3-small-1w` artifact and computes probabilistic `(sum, max, min)` quantiles
//! from the compact `C3AGG001` handoff sent lazily by `c3-small-1w`.

use super::*;

pub const AGG_HANDOFF_MAGIC: &[u8; 8] = b"C3AGG001";
pub const AGG_HANDOFF_CAP: usize =
    16 + MAX_TARGETS * (16 + MAX_HORIZON + 3 * Q * 4 + MAX_OUT_PATCHES * D * 4);

const OFF_TOK_HID_W: usize = 16;
const OFF_TOK_HID_B: usize = OFF_TOK_HID_W + q8_bytes(FF, AGG_TOK_PAD);
const OFF_TOK_OUT_W: usize = OFF_TOK_HID_B + vec_bytes(FF);
const OFF_TOK_OUT_B: usize = OFF_TOK_OUT_W + q8_bytes(D, FF);
const OFF_TOK_RES_W: usize = OFF_TOK_OUT_B + vec_bytes(D);
const OFF_TOK_RES_B: usize = OFF_TOK_RES_W + q8_bytes(D, AGG_TOK_PAD);
const OFF_QUERIES: usize = OFF_TOK_RES_B + vec_bytes(D);
const OFF_LAYERS: usize = OFF_QUERIES + vec_bytes(3 * D);

const L_ATTN_NORM: usize = 0;
const L_ATTN_Q: usize = L_ATTN_NORM + vec_bytes(D);
const L_ATTN_K: usize = L_ATTN_Q + q8_bytes(D, D);
const L_ATTN_V: usize = L_ATTN_K + q8_bytes(D, D);
const L_ATTN_O: usize = L_ATTN_V + q8_bytes(D, D);
const L_ATTN_QNORM: usize = L_ATTN_O + q8_bytes(D, D);
const L_ATTN_KNORM: usize = L_ATTN_QNORM + vec_bytes(HEAD_DIM);
const L_FF_NORM: usize = L_ATTN_KNORM + vec_bytes(HEAD_DIM);
const L_FF_WI: usize = L_FF_NORM + vec_bytes(D);
const L_FF_WO: usize = L_FF_WI + q8_bytes(FF, D);
const L_STRIDE: usize = L_FF_WO + q8_bytes(D, FF);

const OFF_FINAL_NORM: usize = OFF_LAYERS + 2 * L_STRIDE;
const OFF_OUT_HID_W: usize = OFF_FINAL_NORM + vec_bytes(D);
const OFF_OUT_HID_B: usize = OFF_OUT_HID_W + q8_bytes(FF, D);
const OFF_OUT_OUT_W: usize = OFF_OUT_HID_B + vec_bytes(FF);
const OFF_OUT_OUT_B: usize = OFF_OUT_OUT_W + fp16_bytes(Q, FF);
const OFF_OUT_RES_W: usize = OFF_OUT_OUT_B + vec_bytes(Q);
const OFF_OUT_RES_B: usize = OFF_OUT_RES_W + fp16_bytes(Q, D);
pub const AGG_ONLY_BYTES: usize = OFF_OUT_RES_B + vec_bytes(Q);

const _: () = assert!(AGG_ONLY_BYTES == 23_607_112);

const fn sw_len(rows: usize, cols: usize) -> usize {
    rows * (cols / 64)
}
const SW_TOK_HID: usize = 0;
const SW_TOK_OUT: usize = SW_TOK_HID + sw_len(FF, AGG_TOK_PAD);
const SW_TOK_RES: usize = SW_TOK_OUT + sw_len(D, FF);
const SW_LAYERS: usize = SW_TOK_RES + sw_len(D, AGG_TOK_PAD);
const SW_L_Q: usize = 0;
const SW_L_K: usize = SW_L_Q + sw_len(D, D);
const SW_L_V: usize = SW_L_K + sw_len(D, D);
const SW_L_O: usize = SW_L_V + sw_len(D, D);
const SW_L_WI: usize = SW_L_O + sw_len(D, D);
const SW_L_WO: usize = SW_L_WI + sw_len(FF, D);
const SW_L_STRIDE: usize = SW_L_WO + sw_len(D, FF);
const SW_OUT_HID: usize = SW_LAYERS + 2 * SW_L_STRIDE;
const SW_TOTAL: usize = SW_OUT_HID + sw_len(FF, D);

/// Minimal scratch buffers needed by the standalone aggregation head (~5.9 MB total).
pub struct AggScratch {
    k_heads: Vec<f32>,
    v_heads: Vec<f32>,
    hidden: Vec<f32>,
    tok_in: Vec<f32>,
    q_buf: Vec<f32>,
    norm: Vec<f32>,
    tmp: Vec<f32>,
    ff_hid: Vec<f32>,
    qt: QuantTile,
    sum_w: Vec<i16>,
    out_out_f32: Vec<f32>,
    out_res_f32: Vec<f32>,
    scores: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    speeds: [f32; HEAD_DIM / 2],
}

impl AggScratch {
    pub fn new() -> Self {
        let speeds = make_pair_speeds();
        let half = HEAD_DIM / 2;
        let n_pos = 3 + MAX_OUT_PATCHES + 1;
        let mut rope_cos = vec![1.0f32; n_pos * half];
        let mut rope_sin = vec![0.0f32; n_pos * half];
        for idx in 0..n_pos {
            let pf = ((idx as i32) - 1) as f32;
            let off = idx * half;
            for p in (0..half).step_by(2) {
                let (sn, cs) = (pf * speeds[p]).sin_cos();
                rope_cos[off + p] = cs;
                rope_sin[off + p] = sn;
            }
        }
        let seq_cap = 3 + MAX_OUT_PATCHES;
        Self {
            k_heads: vec![0.0; seq_cap * D],
            v_heads: vec![0.0; seq_cap * D],
            hidden: vec![0.0; seq_cap * D],
            tok_in: vec![0.0; MAX_OUT_PATCHES * AGG_TOK_PAD],
            q_buf: vec![0.0; seq_cap * D],
            norm: vec![0.0; TILE * D],
            tmp: vec![0.0; TILE * D],
            ff_hid: vec![0.0; TILE * FF],
            qt: QuantTile::new(),
            sum_w: Vec::new(),
            out_out_f32: Vec::new(),
            out_res_f32: Vec::new(),
            scores: vec![0.0; 4 * MAX_TOKENS],
            rope_cos,
            rope_sin,
            speeds,
        }
    }

    pub fn init_weights(&mut self, w: &[u8]) {
        self.sum_w.resize(SW_TOTAL, 0);
        compute_q8_blk4_sum_w(w, OFF_TOK_HID_W, &mut self.sum_w, SW_TOK_HID, FF, AGG_TOK_PAD);
        compute_q8_blk4_sum_w(w, OFF_TOK_OUT_W, &mut self.sum_w, SW_TOK_OUT, D, FF);
        compute_q8_blk4_sum_w(w, OFF_TOK_RES_W, &mut self.sum_w, SW_TOK_RES, D, AGG_TOK_PAD);
        for pair in 0..2 {
            let aoff = OFF_LAYERS + pair * L_STRIDE;
            let sw = SW_LAYERS + pair * SW_L_STRIDE;
            compute_q8_blk4_sum_w(w, aoff + L_ATTN_Q, &mut self.sum_w, sw + SW_L_Q, D, D);
            compute_q8_blk4_sum_w(w, aoff + L_ATTN_K, &mut self.sum_w, sw + SW_L_K, D, D);
            compute_q8_blk4_sum_w(w, aoff + L_ATTN_V, &mut self.sum_w, sw + SW_L_V, D, D);
            compute_q8_blk4_sum_w(w, aoff + L_ATTN_O, &mut self.sum_w, sw + SW_L_O, D, D);
            compute_q8_blk4_sum_w(w, aoff + L_FF_WI, &mut self.sum_w, sw + SW_L_WI, FF, D);
            compute_q8_blk4_sum_w(w, aoff + L_FF_WO, &mut self.sum_w, sw + SW_L_WO, D, FF);
        }
        compute_q8_blk4_sum_w(w, OFF_OUT_HID_W, &mut self.sum_w, SW_OUT_HID, FF, D);

        // Pre-convert the tiny FP16 output/residual projections (103 x 3072 + 103 x 768 = 1.58 MB f32)
        // once at init so the 3-query output block runs pure FMA with zero f16 decode overhead.
        self.out_out_f32.resize(Q * FF, 0.0);
        for (i, dst) in self.out_out_f32.iter_mut().enumerate() {
            let off = OFF_OUT_OUT_W + i * 2;
            *dst = f16_to_f32(u16::from_le_bytes([w[off], w[off + 1]]));
        }
        self.out_res_f32.resize(Q * D, 0.0);
        for (i, dst) in self.out_res_f32.iter_mut().enumerate() {
            let off = OFF_OUT_RES_W + i * 2;
            *dst = f16_to_f32(u16::from_le_bytes([w[off], w[off + 1]]));
        }
    }
}

/// 4-row blocked `Q8_BLK4` 14-bit lossless `2u7` `vpdpbusd` tile kernel (`T <= 4`),
/// loading each 16-byte weight vector once and reusing it for both `xp_hi` and `xp_lo`.
///
/// # Safety
/// Caller guarantees `rs_ptr`, `rq_ptr`, `sw_ptr`, `xp`, `xsp`, and `yp` cover `IN`, `T`, and `out_dim`.
#[inline(always)]
unsafe fn q8_blk4_2u7_fused_tile<const IN: usize, const T: usize>(
    rs_ptr: *const u8,
    rq_ptr: *const u8,
    sw_ptr: *const i16,
    xp: *const u8,
    xsp: *const f32,
    out_dim: usize,
    yp: *mut f32,
) {
    const { assert!(IN % 64 == 0 && T >= 1 && T <= 4) };
    let ng = IN >> 6;
    let mut a0 = f32x4_splat(0.0);
    let mut a1 = f32x4_splat(0.0);
    let mut a2 = f32x4_splat(0.0);
    let mut a3 = f32x4_splat(0.0);
    // SAFETY: Caller guarantees all pointer ranges match `IN`, `T`, and `out_dim`.
    unsafe {
        for g in 0..ng {
            let w_scale_v = f16x4_load_to_f32x4(rs_ptr.add(g * 8));
            let sw_bias = i32x4_shl(i32x4_extend_low_i16x8(v128_load64_zero(sw_ptr.add(g * 4).cast())), 13);
            let wp_g = rq_ptr.add(g * 256);
            let xp_g = xp.add(g * (QT_GRP_STRIDE * 2));

            macro_rules! do_tok {
                ($t:expr, $acc:ident) => {
                    if T > $t {
                        let xp_hi = xp_g.add($t * 128);
                        let xp_lo = xp_hi.add(64);
                        let mut h0 = i32x4_splat(0);
                        let mut h1 = i32x4_splat(0);
                        let mut h2 = i32x4_splat(0);
                        let mut h3 = i32x4_splat(0);
                        let mut l0 = i32x4_splat(0);
                        let mut l1 = i32x4_splat(0);
                        let mut l2 = i32x4_splat(0);
                        let mut l3 = i32x4_splat(0);
                        macro_rules! c16 {
                            ($off:expr) => {{
                                let xh = v128_load(xp_hi.add($off).cast());
                                let xl = v128_load(xp_lo.add($off).cast());
                                let w0 = v128_load(wp_g.add($off).cast());
                                h0 = i32x4_relaxed_dot_i8x16_i7x16_add(w0, xh, h0);
                                l0 = i32x4_relaxed_dot_i8x16_i7x16_add(w0, xl, l0);
                                let w1 = v128_load(wp_g.add(64 + $off).cast());
                                h1 = i32x4_relaxed_dot_i8x16_i7x16_add(w1, xh, h1);
                                l1 = i32x4_relaxed_dot_i8x16_i7x16_add(w1, xl, l1);
                                let w2 = v128_load(wp_g.add(128 + $off).cast());
                                h2 = i32x4_relaxed_dot_i8x16_i7x16_add(w2, xh, h2);
                                l2 = i32x4_relaxed_dot_i8x16_i7x16_add(w2, xl, l2);
                                let w3 = v128_load(wp_g.add(192 + $off).cast());
                                h3 = i32x4_relaxed_dot_i8x16_i7x16_add(w3, xh, h3);
                                l3 = i32x4_relaxed_dot_i8x16_i7x16_add(w3, xl, l3);
                            }};
                        }
                        c16!(0);
                        c16!(16);
                        c16!(32);
                        c16!(48);
                        let dots_hi = hsum4_i32x4(h0, h1, h2, h3);
                        let dots_lo = hsum4_i32x4(l0, l1, l2, l3);
                        let dots = i32x4_add(i32x4_sub(i32x4_shl(dots_hi, 7), sw_bias), dots_lo);
                        $acc = f32x4_relaxed_madd(f32x4_convert_i32x4(dots), w_scale_v, $acc);
                    }
                };
            }
            do_tok!(0, a0);
            do_tok!(1, a1);
            do_tok!(2, a2);
            do_tok!(3, a3);
        }
        v128_store(yp.cast(), f32x4_mul(a0, f32x4_splat(*xsp)));
        if T > 1 { v128_store(yp.add(out_dim).cast(), f32x4_mul(a1, f32x4_splat(*xsp.add(1)))); }
        if T > 2 { v128_store(yp.add(2 * out_dim).cast(), f32x4_mul(a2, f32x4_splat(*xsp.add(2)))); }
        if T > 3 { v128_store(yp.add(3 * out_dim).cast(), f32x4_mul(a3, f32x4_splat(*xsp.add(3)))); }
    }
}

/// 4-row blocked `Q8_BLK4` 14-bit lossless `2u7` `vpdpbusd` tile kernel (`T = 8`, 8 live XMM accumulators).
///
/// # Safety
/// Caller guarantees `rs_ptr`, `rq_ptr`, `sw_ptr`, `xp`, `xsp`, and `yp` cover `IN`, `8`, and `out_dim`.
#[inline(always)]
unsafe fn q8_blk4_2u7_t8_tile<const IN: usize>(
    rs_ptr: *const u8,
    rq_ptr: *const u8,
    sw_ptr: *const i16,
    xp: *const u8,
    xsp: *const f32,
    out_dim: usize,
    yp: *mut f32,
) {
    const { assert!(IN % 64 == 0) };
    let ng = IN >> 6;
    let mut a0 = f32x4_splat(0.0);
    let mut a1 = f32x4_splat(0.0);
    let mut a2 = f32x4_splat(0.0);
    let mut a3 = f32x4_splat(0.0);
    let mut a4 = f32x4_splat(0.0);
    let mut a5 = f32x4_splat(0.0);
    let mut a6 = f32x4_splat(0.0);
    let mut a7 = f32x4_splat(0.0);
    // SAFETY: Caller guarantees all pointer ranges match `IN`, `8`, and `out_dim`.
    unsafe {
        for g in 0..ng {
            let w_scale_v = f16x4_load_to_f32x4(rs_ptr.add(g * 8));
            let sw_bias = i32x4_shl(i32x4_extend_low_i16x8(v128_load64_zero(sw_ptr.add(g * 4).cast())), 13);
            let wp_g = rq_ptr.add(g * 256);
            let xp_g = xp.add(g * (QT_GRP_STRIDE * 2));

            macro_rules! do_tok {
                ($t:expr, $acc:ident) => {{
                    let xp_hi = xp_g.add($t * 128);
                    let xp_lo = xp_hi.add(64);
                    macro_rules! pass_u7 {
                        ($xp_p:expr) => {{
                            let mut d0 = i32x4_splat(0);
                            let mut d1 = i32x4_splat(0);
                            let mut d2 = i32x4_splat(0);
                            let mut d3 = i32x4_splat(0);
                            macro_rules! c16 {
                                ($off:expr) => {{
                                    let xv = v128_load($xp_p.add($off).cast());
                                    d0 = i32x4_relaxed_dot_i8x16_i7x16_add(v128_load(wp_g.add($off).cast()), xv, d0);
                                    d1 = i32x4_relaxed_dot_i8x16_i7x16_add(v128_load(wp_g.add(64 + $off).cast()), xv, d1);
                                    d2 = i32x4_relaxed_dot_i8x16_i7x16_add(v128_load(wp_g.add(128 + $off).cast()), xv, d2);
                                    d3 = i32x4_relaxed_dot_i8x16_i7x16_add(v128_load(wp_g.add(192 + $off).cast()), xv, d3);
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
                }};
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
        v128_store(yp.add(out_dim).cast(), f32x4_mul(a1, f32x4_splat(*xsp.add(1))));
        v128_store(yp.add(2 * out_dim).cast(), f32x4_mul(a2, f32x4_splat(*xsp.add(2))));
        v128_store(yp.add(3 * out_dim).cast(), f32x4_mul(a3, f32x4_splat(*xsp.add(3))));
        v128_store(yp.add(4 * out_dim).cast(), f32x4_mul(a4, f32x4_splat(*xsp.add(4))));
        v128_store(yp.add(5 * out_dim).cast(), f32x4_mul(a5, f32x4_splat(*xsp.add(5))));
        v128_store(yp.add(6 * out_dim).cast(), f32x4_mul(a6, f32x4_splat(*xsp.add(6))));
        v128_store(yp.add(7 * out_dim).cast(), f32x4_mul(a7, f32x4_splat(*xsp.add(7))));
    }
}

#[inline(never)]
pub fn q8_blk4_2u7_t8_mat<const IN: usize>(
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
    let ng = IN >> 6;
    let blk_bytes = ng * 264;
    let nb = out_dim >> 2;
    let w_base = w[mat_off..mat_off + nb * blk_bytes].as_ptr();
    let sw_base = sum_w[sum_off..sum_off + nb * ng * 4].as_ptr();
    let xp_base = qt.vals.as_ptr() as *const u8;
    let xsp_base = qt.scales.as_ptr();
    let y_base = y.as_mut_ptr();
    for rb in 0..nb {
        let r = rb * 4;
        // SAFETY: Release `assert!` and slice indexing verified all bounds.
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
                if rem >= 8 {
                    q8_blk4_2u7_t8_tile::<IN>(rs_ptr, rq_ptr, sw_ptr, xp, xsp, out_dim, yp);
                    token += 8;
                } else if rem >= 4 {
                    q8_blk4_2u7_fused_tile::<IN, 4>(rs_ptr, rq_ptr, sw_ptr, xp, xsp, out_dim, yp);
                    token += 4;
                } else {
                    match rem {
                        1 => q8_blk4_2u7_fused_tile::<IN, 1>(rs_ptr, rq_ptr, sw_ptr, xp, xsp, out_dim, yp),
                        2 => q8_blk4_2u7_fused_tile::<IN, 2>(rs_ptr, rq_ptr, sw_ptr, xp, xsp, out_dim, yp),
                        _ => q8_blk4_2u7_fused_tile::<IN, 3>(rs_ptr, rq_ptr, sw_ptr, xp, xsp, out_dim, yp),
                    }
                    break;
                }
            }
        }
    }
}

/// 3-token FMA matmul + bias over pre-converted FP32 weights (reuses each weight row 3x for sum/max/min).
#[inline(never)]
pub fn f32_mat_bias_3tok(
    w_f32: &[f32],
    w_bytes: &[u8],
    b_off: usize,
    in_dim: usize,
    out_dim: usize,
    x: &[f32],
    y: &mut [f32],
    add: bool,
) {
    assert!(
        in_dim % 16 == 0
            && w_f32.len() >= out_dim * in_dim
            && w_bytes.len() >= b_off + out_dim * 4
            && x.len() >= 3 * in_dim
            && y.len() >= 3 * out_dim
    );
    // SAFETY: Release `assert!` verified all slice bounds and `in_dim % 16 == 0`.
    unsafe {
        let wp = w_f32.as_ptr();
        let bp = w_bytes.as_ptr().add(b_off);
        let x0 = x.as_ptr();
        let x1 = x0.add(in_dim);
        let x2 = x0.add(2 * in_dim);
        let yp = y.as_mut_ptr();
        for r in 0..out_dim {
            let row = wp.add(r * in_dim);
            let mut a0 = f32x4_splat(0.0);
            let mut a1 = f32x4_splat(0.0);
            let mut a2 = f32x4_splat(0.0);
            let mut b0 = f32x4_splat(0.0);
            let mut b1 = f32x4_splat(0.0);
            let mut b2 = f32x4_splat(0.0);
            for j in (0..in_dim).step_by(8) {
                let w0 = v128_load(row.add(j).cast());
                let w1 = v128_load(row.add(j + 4).cast());
                a0 = f32x4_relaxed_madd(w0, v128_load(x0.add(j).cast()), a0);
                a1 = f32x4_relaxed_madd(w0, v128_load(x1.add(j).cast()), a1);
                a2 = f32x4_relaxed_madd(w0, v128_load(x2.add(j).cast()), a2);
                b0 = f32x4_relaxed_madd(w1, v128_load(x0.add(j + 4).cast()), b0);
                b1 = f32x4_relaxed_madd(w1, v128_load(x1.add(j + 4).cast()), b1);
                b2 = f32x4_relaxed_madd(w1, v128_load(x2.add(j + 4).cast()), b2);
            }
            let sums = hsum4_f32x4(f32x4_add(a0, b0), f32x4_add(a1, b1), f32x4_add(a2, b2), f32x4_splat(0.0));
            let bias = f32::from_le_bytes(*(bp.add(r * 4) as *const [u8; 4]));
            let v0 = f32x4_extract_lane::<0>(sums) + bias;
            let v1 = f32x4_extract_lane::<1>(sums) + bias;
            let v2 = f32x4_extract_lane::<2>(sums) + bias;
            if add {
                *yp.add(r) += v0;
                *yp.add(out_dim + r) += v1;
                *yp.add(2 * out_dim + r) += v2;
            } else {
                *yp.add(r) = v0;
                *yp.add(out_dim + r) = v1;
                *yp.add(2 * out_dim + r) = v2;
            }
        }
    }
}

#[inline(always)]
fn read_u32_slice(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

#[inline(always)]
fn read_f32_slice(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

/// Execute the standalone Q8 aggregation head on a `C3AGG001` handoff buffer.
/// Writes `[n_targets, 3, Q]` (`0=sum, 1=max, 2=min`) into `agg_result`.
#[inline(never)]
pub fn run_agg_sidecar(
    w: &[u8],
    handoff: &[u8],
    s: &mut AggScratch,
    agg_result: &mut [f32],
) -> bool {
    if w.len() != AGG_ONLY_BYTES || handoff.len() < 16 || &handoff[0..8] != AGG_HANDOFF_MAGIC {
        return false;
    }
    let n_targets = read_u32_slice(handoff, 8) as usize;
    let horizon = read_u32_slice(handoff, 12) as usize;
    if !(1..=MAX_TARGETS).contains(&n_targets)
        || !(1..=MAX_HORIZON).contains(&horizon)
        || n_targets * horizon > MAX_TARGET_HORIZON
    {
        return false;
    }
    let f = horizon.div_ceil(PATCH);
    let mask_padded = (horizon + 3) & !3;
    let per_target_bytes = 16 + mask_padded + 3 * Q * 4 + f * D * 4;
    if handoff.len() != 16 + n_targets * per_target_bytes {
        return false;
    }

    let mut pos = 16usize;
    for r in 0..n_targets {
        let loc = read_f32_slice(handoff, pos);
        let scale = read_f32_slice(handoff, pos + 4);
        let num_steps = read_u32_slice(handoff, pos + 8);
        let skip = handoff[pos + 12] != 0;
        pos += 16;

        let eff_mask = &handoff[pos..pos + horizon];
        pos += mask_padded;

        let mut per_mean = [0.0f32; Q];
        let mut per_max = [0.0f32; Q];
        let mut per_min = [0.0f32; Q];
        for v in &mut per_mean {
            *v = read_f32_slice(handoff, pos);
            pos += 4;
        }
        for v in &mut per_max {
            *v = read_f32_slice(handoff, pos);
            pos += 4;
        }
        for v in &mut per_min {
            *v = read_f32_slice(handoff, pos);
            pos += 4;
        }

        // Build token_block inputs: [forecast_embeds(D), patched_mask(16), log1p(num_steps)(1), zero_pad]
        let log_steps = (num_steps as f32).ln_1p();
        let mut keep = [0u8; 3 + MAX_OUT_PATCHES];
        keep[0] = 1;
        keep[1] = 1;
        keep[2] = 1;
        for p in 0..f {
            let dst = &mut s.tok_in[p * AGG_TOK_PAD..(p + 1) * AGG_TOK_PAD];
            // SAFETY: `handoff.len()` was validated to cover all `f * D * 4` bytes and `D % 4 == 0`.
            unsafe {
                let sp = handoff.as_ptr().add(pos);
                let dp = dst.as_mut_ptr();
                for j in (0..D).step_by(4) {
                    v128_store(dp.add(j).cast(), v128_load(sp.add(j * 4).cast()));
                }
            }
            pos += D * 4;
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

        // 1. Queries + token_block ResidualBlock(AGG_TOK_PAD -> FF -> D) -> hidden[(3..3+f)*D]
        for q_i in 0..3 {
            for j in 0..D {
                s.hidden[q_i * D + j] = read_f32_le(w, OFF_QUERIES + (q_i * D + j) * 4);
            }
        }
        let mut pt = 0;
        while pt < f {
            let ch = (f - pt).min(TILE);
            s.qt.prepare_u7(AGG_TOK_PAD, &s.tok_in[pt * AGG_TOK_PAD..(pt + ch) * AGG_TOK_PAD], ch);
            q8_blk4_2u7_t8_mat::<AGG_TOK_PAD>(w, OFF_TOK_HID_W, &s.sum_w, SW_TOK_HID, FF, &s.qt, ch, &mut s.ff_hid[..ch * FF]);
            add_bias_silu_inplace(&mut s.ff_hid[..ch * FF], ch, FF, w, OFF_TOK_HID_B);
            q8_blk4_2u7_t8_mat::<AGG_TOK_PAD>(w, OFF_TOK_RES_W, &s.sum_w, SW_TOK_RES, D, &s.qt, ch, &mut s.tmp[..ch * D]);
            add_bias_bytes(&mut s.tmp[..ch * D], ch, D, w, OFF_TOK_RES_B);
            s.qt.prepare_u7(FF, &s.ff_hid[..ch * FF], ch);
            q8_blk4_2u7_t8_mat::<FF>(w, OFF_TOK_OUT_W, &s.sum_w, SW_TOK_OUT, D, &s.qt, ch, &mut s.hidden[(3 + pt) * D..(3 + pt + ch) * D]);
            add_bias_bytes(&mut s.hidden[(3 + pt) * D..(3 + pt + ch) * D], ch, D, w, OFF_TOK_OUT_B);
            add_slice(&mut s.hidden[(3 + pt) * D..(3 + pt + ch) * D], &s.tmp[..ch * D]);
            pt += ch;
        }

        // 2. Two layers of TimeSelfAttention(logn=False) + FeedForward
        let seq_len = 3 + f;
        let n_active = keep[..seq_len].iter().filter(|&&m| m != 0).count();
        let head_stride = n_active * HEAD_DIM;
        let mut pos_ids = [0i32; 3 + MAX_OUT_PATCHES];
        for (i, pid) in pos_ids.iter_mut().enumerate().take(seq_len) {
            *pid = (i as i32 - 2).max(0);
        }
        for pair in 0..2 {
            let aoff = OFF_LAYERS + pair * L_STRIDE;
            let sw = SW_LAYERS + pair * SW_L_STRIDE;
            let n_q = if pair == 1 { 3 } else { seq_len };
            let mut active_idx = 0usize;
            let mut t = 0;
            while t < seq_len {
                let ch = (seq_len - t).min(TILE);
                rms_norm_rows::<D>(w, aoff + L_ATTN_NORM, &s.hidden[t * D..(t + ch) * D], ch, &mut s.norm[..ch * D]);
                s.qt.prepare_u7(D, &s.norm[..ch * D], ch);
                q8_blk4_2u7_t8_mat::<D>(w, aoff + L_ATTN_K, &s.sum_w, sw + SW_L_K, D, &s.qt, ch, &mut s.tmp[..ch * D]);
                let mut k_idx = active_idx;
                for local in 0..ch {
                    let ti = t + local;
                    if keep[ti] == 0 {
                        continue;
                    }
                    let tok = &mut s.tmp[local * D..(local + 1) * D];
                    for h in 0..HEADS {
                        rms_norm_inplace_head(w, aoff + L_ATTN_KNORM, &mut tok[h * HEAD_DIM..(h + 1) * HEAD_DIM], 1.0);
                    }
                    apply_time_rope_token(tok, pos_ids[ti], &s.rope_cos, &s.rope_sin, &s.speeds);
                    for h in 0..HEADS {
                        let dst_off = h * head_stride + k_idx * HEAD_DIM;
                        s.k_heads[dst_off..dst_off + HEAD_DIM].copy_from_slice(&tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                    }
                    k_idx += 1;
                }
                q8_blk4_2u7_t8_mat::<D>(w, aoff + L_ATTN_V, &s.sum_w, sw + SW_L_V, D, &s.qt, ch, &mut s.tmp[..ch * D]);
                let mut v_idx = active_idx;
                for local in 0..ch {
                    let ti = t + local;
                    if keep[ti] == 0 {
                        continue;
                    }
                    let tok = &s.tmp[local * D..(local + 1) * D];
                    for h in 0..HEADS {
                        let dst_off = h * head_stride + v_idx * HEAD_DIM;
                        s.v_heads[dst_off..dst_off + HEAD_DIM].copy_from_slice(&tok[h * HEAD_DIM..(h + 1) * HEAD_DIM]);
                    }
                    v_idx += 1;
                }
                if t < n_q {
                    let q_ch = (n_q - t).min(ch);
                    let q_dst = &mut s.q_buf[t * D..(t + q_ch) * D];
                    q8_blk4_2u7_t8_mat::<D>(w, aoff + L_ATTN_Q, &s.sum_w, sw + SW_L_Q, D, &s.qt, q_ch, q_dst);
                    for qi in 0..q_ch {
                        let tok = &mut q_dst[qi * D..(qi + 1) * D];
                        for h in 0..HEADS {
                            rms_norm_inplace_head(w, aoff + L_ATTN_QNORM, &mut tok[h * HEAD_DIM..(h + 1) * HEAD_DIM], 1.0);
                        }
                        apply_time_rope_token(tok, pos_ids[t + qi], &s.rope_cos, &s.rope_sin, &s.speeds);
                    }
                }
                active_idx = k_idx;
                t += ch;
            }

            sdpa_heads_hm_inplace(&mut s.q_buf[..n_q * D], &s.k_heads, &s.v_heads, n_q, n_active, &mut s.scores);
            let mut qi_base = 0;
            while qi_base < n_q {
                let ch = (n_q - qi_base).min(TILE);
                s.qt.prepare_u7(D, &s.q_buf[qi_base * D..(qi_base + ch) * D], ch);
                q8_blk4_2u7_t8_mat::<D>(w, aoff + L_ATTN_O, &s.sum_w, sw + SW_L_O, D, &s.qt, ch, &mut s.tmp[..ch * D]);
                add_slice(&mut s.hidden[qi_base * D..(qi_base + ch) * D], &s.tmp[..ch * D]);
                qi_base += ch;
            }

            let mut t = 0;
            while t < n_q {
                let ch = (n_q - t).min(TILE);
                rms_norm_rows::<D>(w, aoff + L_FF_NORM, &s.hidden[t * D..(t + ch) * D], ch, &mut s.norm[..ch * D]);
                s.qt.prepare_u7(D, &s.norm[..ch * D], ch);
                q8_blk4_2u7_t8_mat::<D>(w, aoff + L_FF_WI, &s.sum_w, sw + SW_L_WI, FF, &s.qt, ch, &mut s.ff_hid[..ch * FF]);
                silu_inplace(&mut s.ff_hid[..ch * FF]);
                s.qt.prepare_u7(FF, &s.ff_hid[..ch * FF], ch);
                q8_blk4_2u7_t8_mat::<FF>(w, aoff + L_FF_WO, &s.sum_w, sw + SW_L_WO, D, &s.qt, ch, &mut s.tmp[..ch * D]);
                add_slice(&mut s.hidden[t * D..(t + ch) * D], &s.tmp[..ch * D]);
                t += ch;
            }
        }

        // 3. final_layer_norm + output_block on the 3 query tokens -> corr [3, Q]
        rms_norm_rows::<D>(w, OFF_FINAL_NORM, &s.hidden[..3 * D], 3, &mut s.norm[..3 * D]);
        s.qt.prepare_u7(D, &s.norm[..3 * D], 3);
        q8_blk4_2u7_t8_mat::<D>(w, OFF_OUT_HID_W, &s.sum_w, SW_OUT_HID, FF, &s.qt, 3, &mut s.ff_hid[..3 * FF]);
        add_bias_silu_inplace(&mut s.ff_hid[..3 * FF], 3, FF, w, OFF_OUT_HID_B);
        let mut corr = [0.0f32; 3 * Q];
        f32_mat_bias_3tok(&s.out_out_f32, w, OFF_OUT_OUT_B, FF, Q, &s.ff_hid[..3 * FF], &mut corr, false);
        f32_mat_bias_3tok(&s.out_res_f32, w, OFF_OUT_RES_B, D, Q, &s.norm[..3 * D], &mut corr, true);

        // 4. Gated residual + clamp min <= mean <= max + inverse norm + sum=mean*num_steps + cummax
        let ns_f = (num_steps.max(1)) as f32;
        let gate = 1.0 - 1.0 / ns_f;
        let out_3q = &mut agg_result[r * 3 * Q..(r + 1) * 3 * Q];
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

    agg_result[..n_targets * 3 * Q].iter().all(|v| v.is_finite())
}
