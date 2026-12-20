use super::*;
use ephyra::{Config, Source, check};

const CANARY_PAD: usize = 64;

/// Canary-guarded buffer for WASM linear memory OOB detection.
///
/// Out-of-bounds writes in WASM linear memory do not trap if they land inside
/// the allocated heap; surrounding every input/output slice with distinct
/// leading and trailing sentinels catches off-by-one and vector-overrun bugs.
struct GuardedBuf<T: Copy> {
    data: Vec<T>,
    len: usize,
    sentinel: T,
}

impl<T: Copy> GuardedBuf<T> {
    fn from_slice(src: &[T], sentinel: T) -> Self {
        let mut data = Vec::with_capacity(CANARY_PAD * 2 + src.len());
        data.resize(CANARY_PAD, sentinel);
        data.extend_from_slice(src);
        data.resize(CANARY_PAD * 2 + src.len(), sentinel);
        Self { data, len: src.len(), sentinel }
    }

    fn filled(len: usize, fill: T, sentinel: T) -> Self {
        let mut data = Vec::with_capacity(CANARY_PAD * 2 + len);
        data.resize(CANARY_PAD, sentinel);
        data.resize(CANARY_PAD + len, fill);
        data.resize(CANARY_PAD * 2 + len, sentinel);
        Self { data, len, sentinel }
    }

    fn as_slice(&self) -> &[T] {
        &self.data[CANARY_PAD..CANARY_PAD + self.len]
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data[CANARY_PAD..CANARY_PAD + self.len]
    }
}

impl GuardedBuf<f32> {
    /// Quiet-NaN sentinel so accidental OOB reads poison math results immediately.
    const SENTINEL: f32 = f32::from_bits(0x7FC1_CAFE);

    fn new_f32(src: &[f32]) -> Self {
        Self::from_slice(src, Self::SENTINEL)
    }

    fn zeros_f32(len: usize) -> Self {
        Self::filled(len, 0.0, Self::SENTINEL)
    }

    fn check_canaries(&self, label: &str) -> Result<(), String> {
        let want = self.sentinel.to_bits();
        for i in 0..CANARY_PAD {
            if self.data[i].to_bits() != want {
                return Err(format!(
                    "{label}: leading f32 canary corrupted at offset -{}",
                    CANARY_PAD - i
                ));
            }
            let tail_idx = CANARY_PAD + self.len + i;
            if self.data[tail_idx].to_bits() != want {
                return Err(format!(
                    "{label}: trailing f32 canary corrupted at offset +{i}"
                ));
            }
        }
        Ok(())
    }
}

impl GuardedBuf<u8> {
    const SENTINEL: u8 = 0xA5;

    fn new_u8(src: &[u8]) -> Self {
        Self::from_slice(src, Self::SENTINEL)
    }

    fn check_canaries(&self, label: &str) -> Result<(), String> {
        for i in 0..CANARY_PAD {
            if self.data[i] != self.sentinel {
                return Err(format!(
                    "{label}: leading u8 canary corrupted at offset -{}",
                    CANARY_PAD - i
                ));
            }
            let tail_idx = CANARY_PAD + self.len + i;
            if self.data[tail_idx] != self.sentinel {
                return Err(format!(
                    "{label}: trailing u8 canary corrupted at offset +{i}"
                ));
            }
        }
        Ok(())
    }
}

impl GuardedBuf<i16> {
    const SENTINEL: i16 = 0x5A5A_u16 as i16;

    fn new_i16(src: &[i16]) -> Self {
        Self::from_slice(src, Self::SENTINEL)
    }

    fn check_canaries(&self, label: &str) -> Result<(), String> {
        for i in 0..CANARY_PAD {
            if self.data[i] != self.sentinel {
                return Err(format!(
                    "{label}: leading i16 canary corrupted at offset -{}",
                    CANARY_PAD - i
                ));
            }
            let tail_idx = CANARY_PAD + self.len + i;
            if self.data[tail_idx] != self.sentinel {
                return Err(format!(
                    "{label}: trailing i16 canary corrupted at offset +{i}"
                ));
            }
        }
        Ok(())
    }
}

fn pbt_cfg(tests: u64, seed: u64) -> Config {
    Config::default().tests(tests).seed(seed).no_regressions()
}

fn gen_f32_range(g: &mut Source, lo: f32, hi: f32) -> f32 {
    let u = g.int(0u32..=1_000_000) as f32 / 1_000_000.0;
    lo + (hi - lo) * u
}

fn gen_f32_vec(g: &mut Source, len: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..len).map(|_| gen_f32_range(g, lo, hi)).collect()
}

fn pack_f32_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_f16_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}

fn check_close(got: f32, want: f32, atol: f32, rtol: f32, ctx: &str) -> Result<(), String> {
    if !got.is_finite() {
        return Err(format!("{ctx}: got non-finite {got} (want {want})"));
    }
    let diff = (got - want).abs();
    let tol = atol + rtol * want.abs();
    if diff > tol {
        return Err(format!(
            "{ctx}: got={got} want={want} diff={diff} > tol={tol} (atol={atol}, rtol={rtol})"
        ));
    }
    Ok(())
}

#[test]
fn simd_f16_exhaustive_conversion_matches_scalar() {
    // Exhaustively test all 65,536 IEEE 754 binary16 bit patterns (excluding NaN/Inf where
    // the fast kernel is only used on finite weights/scales).
    let mut finite_bits = Vec::with_capacity(65536);
    for bits in 0u16..=u16::MAX {
        let exp = (bits >> 10) & 0x1F;
        if exp != 31 {
            finite_bits.push(bits);
        }
    }
    assert!(finite_bits.len() >= 63488);
    let mut raw = Vec::with_capacity(finite_bits.len() * 2);
    for &b in &finite_bits {
        raw.extend_from_slice(&b.to_le_bytes());
    }
    let guarded = GuardedBuf::new_u8(&raw);
    let bytes = guarded.as_slice();
    for chunk in 0..(finite_bits.len() / 4) {
        let off = chunk * 8;
        let v = unsafe { f16x4_load_to_f32x4(bytes.as_ptr().add(off)) };
        let lanes = [
            f32x4_extract_lane::<0>(v),
            f32x4_extract_lane::<1>(v),
            f32x4_extract_lane::<2>(v),
            f32x4_extract_lane::<3>(v),
        ];
        for lane in 0..4 {
            let bits = finite_bits[chunk * 4 + lane];
            let want = f16_to_f32(bits);
            assert_eq!(
                lanes[lane].to_bits(),
                want.to_bits(),
                "f16x4_load_to_f32x4 mismatch for bits=0x{bits:04x}: got={} want={want}",
                lanes[lane]
            );
        }
    }
    guarded.check_canaries("f16_exhaustive").unwrap();
}

#[test]
fn ephyra_fast_exp_softplus_sinh_match_scalar() {
    let report = check(
        &pbt_cfg(400, 0xC3_0001),
        |g: &mut Source| {
            let neg_x: [f32; 4] = std::array::from_fn(|i| match g.int(0..=5) {
                0 => 0.0,
                1 => -100.0 - i as f32,
                2 => -87.33654 - 0.1 * i as f32,
                _ => gen_f32_range(g, -40.0, 0.0),
            });
            let sp_x: [f32; 4] = std::array::from_fn(|_| gen_f32_range(g, -25.0, 25.0));
            let sh_x: [f32; 4] = std::array::from_fn(|_| gen_f32_range(g, -8.0, 8.0));
            (neg_x, sp_x, sh_x)
        },
        |(neg_x, sp_x, sh_x)| -> Result<(), String> {
            let ev = fast_exp_neg_x4(f32x4(neg_x[0], neg_x[1], neg_x[2], neg_x[3]));
            let got_e = [
                f32x4_extract_lane::<0>(ev),
                f32x4_extract_lane::<1>(ev),
                f32x4_extract_lane::<2>(ev),
                f32x4_extract_lane::<3>(ev),
            ];
            for i in 0..4 {
                let want = neg_x[i].exp();
                check_close(got_e[i], want, 1e-6, 1e-5, "fast_exp_neg_x4")?;
            }

            let sv = softplus_x4(f32x4(sp_x[0], sp_x[1], sp_x[2], sp_x[3]));
            let got_s = [
                f32x4_extract_lane::<0>(sv),
                f32x4_extract_lane::<1>(sv),
                f32x4_extract_lane::<2>(sv),
                f32x4_extract_lane::<3>(sv),
            ];
            for i in 0..4 {
                let want = softplus(sp_x[i]);
                check_close(got_s[i], want, 1e-5, 1e-5, "softplus_x4")?;
            }

            let hv = sinh_x4(f32x4(sh_x[0], sh_x[1], sh_x[2], sh_x[3]));
            let got_h = [
                f32x4_extract_lane::<0>(hv),
                f32x4_extract_lane::<1>(hv),
                f32x4_extract_lane::<2>(hv),
                f32x4_extract_lane::<3>(hv),
            ];
            for i in 0..4 {
                let want = sh_x[i].sinh();
                check_close(got_h[i], want, 1e-4, 2e-5, "sinh_x4")?;
            }
            Ok(())
        },
    );
    report.assert_passed();
}

#[test]
fn ephyra_add_bias_silu_and_silu_inplace_canary_differential() {
    let report = check(
        &pbt_cfg(150, 0xC3_0002),
        |g: &mut Source| {
            let n_tokens = [0, 1, 2, 3, 4, 5, 7, 8, 13][g.int(0..=8)];
            let out_dim = [8, 16, 24, 64, 128][g.int(0..=4)];
            let x = gen_f32_vec(g, n_tokens * out_dim, -8.0, 8.0);
            let bias = gen_f32_vec(g, out_dim, -2.0, 2.0);
            let lead_pad = g.int(0..=4) * 4;
            (n_tokens, out_dim, x, bias, lead_pad)
        },
        |(n_tokens, out_dim, x, bias, lead_pad)| -> Result<(), String> {
            let mut w_raw = vec![0u8; lead_pad];
            w_raw.extend_from_slice(&pack_f32_le_bytes(&bias));
            let w_guard = GuardedBuf::new_u8(&w_raw);
            let mut x_guard = GuardedBuf::new_f32(&x);

            add_bias_silu_inplace(x_guard.as_mut_slice(), n_tokens, out_dim, w_guard.as_slice(), lead_pad);

            w_guard.check_canaries("add_bias_silu_inplace.w")?;
            x_guard.check_canaries("add_bias_silu_inplace.x")?;

            let got = x_guard.as_slice();
            for t in 0..n_tokens {
                for c in 0..out_dim {
                    let v = x[t * out_dim + c] + bias[c];
                    let want = v / (1.0 + (-v).exp());
                    check_close(got[t * out_dim + c], want, 2e-5, 2e-5, "add_bias_silu_inplace")?;
                }
            }

            // Also verify silu_inplace on arbitrary non-multiple-of-4 lengths.
            let mut s_guard = GuardedBuf::new_f32(&x);
            silu_inplace(s_guard.as_mut_slice());
            s_guard.check_canaries("silu_inplace")?;
            for (i, &v) in x.iter().enumerate() {
                let want = v / (1.0 + (-v).exp());
                check_close(s_guard.as_slice()[i], want, 2e-5, 2e-5, "silu_inplace")?;
            }
            Ok(())
        },
    );
    report.assert_passed();
}

#[test]
fn ephyra_rms_norm_and_rope_canary_differential() {
    let report = check(
        &pbt_cfg(150, 0xC3_0003),
        |g: &mut Source| {
            let n_rows = [0, 1, 2, 3, 5, 8][g.int(0..=5)];
            let all_zero = g.bool_with(0.1);
            let x = if all_zero {
                vec![0.0f32; n_rows * HEAD_DIM]
            } else {
                gen_f32_vec(g, n_rows * HEAD_DIM, -6.0, 6.0)
            };
            let gamma = gen_f32_vec(g, HEAD_DIM, -2.0, 2.0);
            let theta = gen_f32_vec(g, HEAD_DIM / 2, -core::f32::consts::PI, core::f32::consts::PI);
            let cos_h: Vec<f32> = theta.iter().map(|t| t.cos()).collect();
            let sin_h: Vec<f32> = theta.iter().map(|t| t.sin()).collect();
            let scale_mult = gen_f32_range(g, 0.1, 2.0);
            (n_rows, x, gamma, cos_h, sin_h, scale_mult)
        },
        |(n_rows, x, gamma, cos_h, sin_h, scale_mult)| -> Result<(), String> {
            let w_guard = GuardedBuf::new_u8(&pack_f32_le_bytes(&gamma));
            let x_guard = GuardedBuf::new_f32(&x);
            let mut y_guard = GuardedBuf::zeros_f32(n_rows * HEAD_DIM);

            rms_norm_rows::<HEAD_DIM>(w_guard.as_slice(), 0, x_guard.as_slice(), n_rows, y_guard.as_mut_slice());
            w_guard.check_canaries("rms_norm_rows.w")?;
            x_guard.check_canaries("rms_norm_rows.x")?;
            y_guard.check_canaries("rms_norm_rows.y")?;

            for r in 0..n_rows {
                let row = &x[r * HEAD_DIM..(r + 1) * HEAD_DIM];
                let mean_sq = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / HEAD_DIM as f64;
                let inv = (mean_sq + 1e-6).sqrt().recip() as f32;
                for i in 0..HEAD_DIM {
                    let want = row[i] * inv * gamma[i];
                    check_close(y_guard.as_slice()[r * HEAD_DIM + i], want, 2e-5, 2e-5, "rms_norm_rows")?;
                }
            }

            #[cfg(feature = "c3-mini")]
            if n_rows > 0 {
                let src_guard = GuardedBuf::new_f32(&x[..HEAD_DIM]);
                let mut dst_guard = GuardedBuf::zeros_f32(HEAD_DIM);
                let cos_guard = GuardedBuf::new_f32(&cos_h);
                let sin_guard = GuardedBuf::new_f32(&sin_h);

                rms_norm_rope_head_copy(
                    w_guard.as_slice(),
                    0,
                    src_guard.as_slice(),
                    dst_guard.as_mut_slice(),
                    cos_guard.as_slice(),
                    sin_guard.as_slice(),
                    scale_mult,
                );
                src_guard.check_canaries("rms_norm_rope_head_copy.src")?;
                dst_guard.check_canaries("rms_norm_rope_head_copy.dst")?;
                cos_guard.check_canaries("rms_norm_rope_head_copy.cos")?;
                sin_guard.check_canaries("rms_norm_rope_head_copy.sin")?;

                let row = &x[..HEAD_DIM];
                let mean_sq = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / HEAD_DIM as f64;
                let inv = (mean_sq + 1e-6).sqrt().recip() as f32 * scale_mult;
                let norm: Vec<f32> = (0..HEAD_DIM).map(|i| row[i] * inv * gamma[i]).collect();
                let half = HEAD_DIM / 2;
                for i in 0..half {
                    let want_lo = norm[i] * cos_h[i] - norm[i + half] * sin_h[i];
                    let want_hi = norm[i + half] * cos_h[i] + norm[i] * sin_h[i];
                    check_close(dst_guard.as_slice()[i], want_lo, 3e-5, 3e-5, "rms_norm_rope.lo")?;
                    check_close(dst_guard.as_slice()[i + half], want_hi, 3e-5, 3e-5, "rms_norm_rope.hi")?;
                }
            }
            #[cfg(not(feature = "c3-mini"))]
            let _ = (cos_h, sin_h, scale_mult);
            Ok(())
        },
    );
    report.assert_passed();
}

#[test]
fn ephyra_fp16_mat_bias_and_4out_canary_differential() {
    let report = check(
        &pbt_cfg(100, 0xC3_0004),
        |g: &mut Source| {
            let n = [1, 2, 3, 4, 5, 7, 8, 15, 16, 17][g.int(0..=9)];
            let in_dim = [16, 32, 64][g.int(0..=2)];
            let out_dim = [4, 8, 12, 16][g.int(0..=3)];
            let add = g.bool_with(0.5);
            let w_f32 = gen_f32_vec(g, out_dim * in_dim, -1.5, 1.5);
            let bias = gen_f32_vec(g, out_dim, -1.0, 1.0);
            let x = gen_f32_vec(g, n * in_dim, -2.0, 2.0);
            let y_init = gen_f32_vec(g, n * out_dim, -1.0, 1.0);
            (n, in_dim, out_dim, add, w_f32, bias, x, y_init)
        },
        |(n, in_dim, out_dim, add, w_f32, bias, x, y_init)| -> Result<(), String> {
            let w_bytes = pack_f16_le_bytes(&w_f32);
            let b_bytes = pack_f32_le_bytes(&bias);
            let w_off = 0usize;
            let b_off = w_bytes.len();
            let mut blob = Vec::with_capacity(w_bytes.len() + b_bytes.len());
            blob.extend_from_slice(&w_bytes);
            blob.extend_from_slice(&b_bytes);

            let w_guard = GuardedBuf::new_u8(&blob);
            let x_guard = GuardedBuf::new_f32(&x);
            let mut y_guard = GuardedBuf::new_f32(&y_init);

            fp16_mat_bias(
                w_guard.as_slice(),
                w_off,
                b_off,
                in_dim,
                out_dim,
                x_guard.as_slice(),
                n,
                y_guard.as_mut_slice(),
                add,
            );
            w_guard.check_canaries("fp16_mat_bias.w")?;
            x_guard.check_canaries("fp16_mat_bias.x")?;
            y_guard.check_canaries("fp16_mat_bias.y")?;

            // Clean-room scalar oracle using exact binary16-decoded weights.
            let w_deq: Vec<f32> = w_f32.iter().map(|&v| f16_to_f32(f32_to_f16(v))).collect();
            for t in 0..n {
                for r in 0..out_dim {
                    let mut acc = bias[r] as f64;
                    for c in 0..in_dim {
                        acc += (w_deq[r * in_dim + c] as f64) * (x[t * in_dim + c] as f64);
                    }
                    let want = if add { y_init[t * out_dim + r] + acc as f32 } else { acc as f32 };
                    check_close(y_guard.as_slice()[t * out_dim + r], want, 2e-4, 2e-4, "fp16_mat_bias")?;
                }
            }

            // Also verify pack_fp16_to_fp32_4out + f32_mat_bias_4out when in_dim == 64.
            #[cfg(feature = "c3-mini")]
            if in_dim == 64 {
                let mut w4_guard = GuardedBuf::zeros_f32(out_dim * in_dim);
                pack_fp16_to_fp32_4out(w_guard.as_slice(), w_off, out_dim, in_dim, w4_guard.as_mut_slice());
                w4_guard.check_canaries("pack_fp16_to_fp32_4out")?;

                let mut y4_guard = GuardedBuf::new_f32(&y_init);
                f32_mat_bias_4out::<64>(
                    w4_guard.as_slice(),
                    unsafe { w_guard.as_slice().as_ptr().add(b_off) },
                    out_dim,
                    x_guard.as_slice(),
                    n,
                    y4_guard.as_mut_slice(),
                    add,
                );
                y4_guard.check_canaries("f32_mat_bias_4out")?;
                for i in 0..(n * out_dim) {
                    check_close(
                        y4_guard.as_slice()[i],
                        y_guard.as_slice()[i],
                        2e-4,
                        2e-4,
                        "f32_mat_bias_4out_vs_fp16",
                    )?;
                }
            }
            Ok(())
        },
    );
    report.assert_passed();
}

#[cfg(any(feature = "c3-mini", feature = "c3-small-agg"))]
#[test]
fn ephyra_q8_blk4_mat_canary_differential() {
    const IN: usize = 128;
    const NG: usize = IN / 64;

    let report = check(
        &pbt_cfg(100, 0xC3_0005),
        |g: &mut Source| {
            let n = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16][g.int(0..=10)];
            let nb = [1, 2, 3, 4][g.int(0..=3)];
            let out_dim = nb * 4;
            let x = gen_f32_vec(g, n * IN, -4.0, 4.0);
            let mut w_scales = Vec::with_capacity(nb * NG * 4);
            for _ in 0..(nb * NG * 4) {
                w_scales.push(gen_f32_range(g, 0.001, 0.05));
            }
            let mut w_q = Vec::with_capacity(nb * NG * 256);
            for _ in 0..(nb * NG * 256) {
                w_q.push(g.int(-127i8..=127i8));
            }
            (n, nb, out_dim, x, w_scales, w_q)
        },
        |(n, nb, out_dim, x, w_scales, w_q)| -> Result<(), String> {
            // Pack Q8_BLK4 blocks: per 4-row block, [ng * 8 B f16 scales | ng * 256 B i8 weights].
            let blk_bytes = NG * 264;
            let mut w_blob = vec![0u8; nb * blk_bytes];
            let mut sum_w = vec![0i16; nb * NG * 4];
            for rb in 0..nb {
                let blk = &mut w_blob[rb * blk_bytes..(rb + 1) * blk_bytes];
                for g in 0..NG {
                    for r4 in 0..4 {
                        let s_idx = (rb * NG + g) * 4 + r4;
                        let h = f32_to_f16(w_scales[s_idx]);
                        let s_off = g * 8 + r4 * 2;
                        blk[s_off..s_off + 2].copy_from_slice(&h.to_le_bytes());

                        let q_src_off = (rb * NG + g) * 256 + r4 * 64;
                        let q_dst_off = NG * 8 + g * 256 + r4 * 64;
                        let mut acc_i32 = 0i32;
                        for k in 0..64 {
                            let qv = w_q[q_src_off + k];
                            blk[q_dst_off + k] = qv as u8;
                            acc_i32 += qv as i32;
                        }
                        sum_w[s_idx] = acc_i32 as i16;
                    }
                }
            }

            let w_guard = GuardedBuf::new_u8(&w_blob);
            let sw_guard = GuardedBuf::new_i16(&sum_w);
            let x_guard = GuardedBuf::new_f32(&x);
            let mut y_guard = GuardedBuf::zeros_f32(n * out_dim);

            let mut qt = QuantTile::new();
            qt.prepare_u7(IN, x_guard.as_slice(), n);
            q8_blk4_mat::<IN>(
                w_guard.as_slice(),
                0,
                sw_guard.as_slice(),
                0,
                out_dim,
                &qt,
                n,
                y_guard.as_mut_slice(),
            );

            w_guard.check_canaries("q8_blk4_mat.w")?;
            sw_guard.check_canaries("q8_blk4_mat.sw")?;
            x_guard.check_canaries("q8_blk4_mat.x")?;
            y_guard.check_canaries("q8_blk4_mat.y")?;

            // Clean-room scalar oracle: dequantize packed weights and dot with input x.
            for t in 0..n {
                for rb in 0..nb {
                    for r4 in 0..4 {
                        let r = rb * 4 + r4;
                        let mut acc = 0.0f64;
                        for g in 0..NG {
                            let s_idx = (rb * NG + g) * 4 + r4;
                            let ws = f16_to_f32(f32_to_f16(w_scales[s_idx])) as f64;
                            let q_src_off = (rb * NG + g) * 256 + r4 * 64;
                            let mut gdot = 0.0f64;
                            for k in 0..64 {
                                gdot += (w_q[q_src_off + k] as f64) * (x[t * IN + g * 64 + k] as f64);
                            }
                            acc += gdot * ws;
                        }
                        // 2u7 activation quantization is 14-bit (~1e-4 relative accuracy).
                        check_close(y_guard.as_slice()[t * out_dim + r], acc as f32, 2e-2, 2e-3, "q8_blk4_mat")?;
                    }
                }
            }
            Ok(())
        },
    );
    report.assert_passed();
}

#[test]
fn ephyra_softmax_and_accum_v_canary_differential() {
    let report = check(
        &pbt_cfg(120, 0xC3_0006),
        |g: &mut Source| {
            let n_active = [1, 2, 3, 4, 5, 7, 8, 15, 16, 63, 64, 65, 129][g.int(0..=12)];
            let mode = g.int(0..=3);
            let mut s0 = Vec::with_capacity(n_active);
            let mut s1 = Vec::with_capacity(n_active);
            for _ in 0..n_active {
                let (v0, v1) = match mode {
                    0 => (gen_f32_range(g, -12.0, 12.0), gen_f32_range(g, -12.0, 12.0)),
                    // Sparse regime: many scores <= -100 to exercise SIMD compaction masks m=0..15
                    1 => (
                        if g.bool_with(0.65) { -120.0 } else { gen_f32_range(g, -6.0, 6.0) },
                        if g.bool_with(0.65) { -120.0 } else { gen_f32_range(g, -6.0, 6.0) },
                    ),
                    // Equal scores
                    2 => (0.5, -0.5),
                    // Extreme negative scores
                    _ => (-200.0, -200.0),
                };
                s0.push(v0);
                s1.push(v1);
            }
            let v_rows = gen_f32_vec(g, n_active * HEAD_DIM, -3.0, 3.0);
            (n_active, s0, s1, v_rows)
        },
        |(n_active, s0, s1, v_rows)| -> Result<(), String> {
            let max0 = s0.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let max1 = s1.iter().copied().fold(f32::NEG_INFINITY, f32::max);

            let v_guard = GuardedBuf::new_f32(&v_rows);
            let mut s0_guard = GuardedBuf::new_f32(&s0);
            let mut dst0_guard = GuardedBuf::zeros_f32(HEAD_DIM);

            softmax_and_accum_v(
                s0_guard.as_mut_slice(),
                max0,
                n_active,
                v_guard.as_slice().as_ptr(),
                dst0_guard.as_mut_slice().as_mut_ptr(),
            );
            s0_guard.check_canaries("softmax_and_accum_v.scores")?;
            v_guard.check_canaries("softmax_and_accum_v.v")?;
            dst0_guard.check_canaries("softmax_and_accum_v.dst")?;

            let mut s0_2q = GuardedBuf::new_f32(&s0);
            let mut s1_2q = GuardedBuf::new_f32(&s1);
            let mut dst0_2q = GuardedBuf::zeros_f32(HEAD_DIM);
            let mut dst1_2q = GuardedBuf::zeros_f32(HEAD_DIM);

            softmax_and_accum_v_2q(
                s0_2q.as_mut_slice(),
                max0,
                s1_2q.as_mut_slice(),
                max1,
                n_active,
                v_guard.as_slice().as_ptr(),
                dst0_2q.as_mut_slice().as_mut_ptr(),
                dst1_2q.as_mut_slice().as_mut_ptr(),
            );
            s0_2q.check_canaries("softmax_and_accum_v_2q.s0")?;
            s1_2q.check_canaries("softmax_and_accum_v_2q.s1")?;
            v_guard.check_canaries("softmax_and_accum_v_2q.v")?;
            dst0_2q.check_canaries("softmax_and_accum_v_2q.dst0")?;
            dst1_2q.check_canaries("softmax_and_accum_v_2q.dst1")?;

            let oracle = |scores: &[f32], max_s: f32| -> [f32; HEAD_DIM] {
                let mut exps = Vec::with_capacity(n_active);
                let mut sum = 0.0f64;
                for &sc in scores {
                    let e = ((sc - max_s) as f64).exp();
                    exps.push(e);
                    sum += e;
                }
                let mut out = [0.0f32; HEAD_DIM];
                if sum > 0.0 {
                    for d in 0..HEAD_DIM {
                        let mut acc = 0.0f64;
                        for k in 0..n_active {
                            acc += exps[k] * (v_rows[k * HEAD_DIM + d] as f64);
                        }
                        out[d] = (acc / sum) as f32;
                    }
                }
                out
            };

            let want0 = oracle(&s0, max0);
            let want1 = oracle(&s1, max1);
            for d in 0..HEAD_DIM {
                check_close(dst0_guard.as_slice()[d], want0[d], 2e-5, 2e-5, "softmax_and_accum_v")?;
                check_close(dst0_2q.as_slice()[d], want0[d], 2e-5, 2e-5, "softmax_and_accum_v_2q.q0")?;
                check_close(dst1_2q.as_slice()[d], want1[d], 2e-5, 2e-5, "softmax_and_accum_v_2q.q1")?;
            }
            Ok(())
        },
    );
    report.assert_passed();
}

#[test]
fn guarded_buf_detects_leading_and_trailing_overruns() {
    let mut b = GuardedBuf::zeros_f32(8);
    assert!(b.check_canaries("clean").is_ok());
    // Simulate a 1-element trailing OOB write (does not trap in WASM linear memory).
    b.data[CANARY_PAD + 8] = 0.0;
    assert!(b.check_canaries("trailing").is_err());

    let mut b2 = GuardedBuf::zeros_f32(8);
    // Simulate a 1-element leading OOB write.
    b2.data[CANARY_PAD - 1] = 0.0;
    assert!(b2.check_canaries("leading").is_err());
}

#[cfg(feature = "c3-small-1w")]
#[test]
fn ephyra_q4a_blk4_mat_canary_differential() {
    const IN: usize = 128;
    const NG: usize = IN / 64;

    let report = check(
        &pbt_cfg(100, 0xC3_0010),
        |g: &mut Source| {
            let n = [1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16][g.int(0..=10)];
            let nb = [1, 2, 3, 4][g.int(0..=3)];
            let out_dim = nb * 4;
            let x = gen_f32_vec(g, n * IN, -4.0, 4.0);
            let w_scales: Vec<f32> = (0..(nb * NG * 4)).map(|_| gen_f32_range(g, 0.005, 0.2)).collect();
            let w_zeros: Vec<f32> = (0..(nb * NG * 4)).map(|_| gen_f32_range(g, -1.5, 0.5)).collect();
            let w_q: Vec<u8> = (0..(nb * NG * 256)).map(|_| g.int(0u8..=15u8)).collect();
            (n, nb, out_dim, x, w_scales, w_zeros, w_q)
        },
        |(n, nb, out_dim, x, w_scales, w_zeros, w_q)| -> Result<(), String> {
            // Pack Q4a_BLK4: per 4-row block, [ng*8 B f16 scales | ng*8 B f16 zeros | ng*128 B nibbles].
            let blk_bytes = NG * 144;
            let mut w_blob = vec![0u8; nb * blk_bytes];
            for rb in 0..nb {
                let blk = &mut w_blob[rb * blk_bytes..(rb + 1) * blk_bytes];
                for g in 0..NG {
                    for r4 in 0..4 {
                        let s_idx = (rb * NG + g) * 4 + r4;
                        let hs = f32_to_f16(w_scales[s_idx]);
                        let hz = f32_to_f16(w_zeros[s_idx]);
                        blk[g * 8 + r4 * 2..g * 8 + r4 * 2 + 2].copy_from_slice(&hs.to_le_bytes());
                        blk[NG * 8 + g * 8 + r4 * 2..NG * 8 + g * 8 + r4 * 2 + 2].copy_from_slice(&hz.to_le_bytes());
                        let q_src = (rb * NG + g) * 256 + r4 * 64;
                        let q_dst = NG * 16 + g * 128 + r4 * 32;
                        for k in 0..16 {
                            blk[q_dst + k] = w_q[q_src + k] | (w_q[q_src + 16 + k] << 4);
                            blk[q_dst + 16 + k] = w_q[q_src + 32 + k] | (w_q[q_src + 48 + k] << 4);
                        }
                    }
                }
            }

            let w_guard = GuardedBuf::new_u8(&w_blob);
            let x_guard = GuardedBuf::new_f32(&x);
            let mut y_guard = GuardedBuf::zeros_f32(n * out_dim);

            let mut qt = QuantTile::new();
            qt.prepare(IN, x_guard.as_slice(), n);
            small_1w::q4a_blk4_mat::<IN>(w_guard.as_slice(), 0, out_dim, &qt, n, y_guard.as_mut_slice());

            let mut y_i8_guard = GuardedBuf::zeros_f32(n * out_dim);
            small_1w::prepare_qt_i8_1w(&mut qt, IN, x_guard.as_slice(), n, false);
            small_1w::q4a_blk4_i8_mat::<IN>(w_guard.as_slice(), 0, out_dim, &qt, n, y_i8_guard.as_mut_slice());

            w_guard.check_canaries("q4a_blk4_mat.w")?;
            x_guard.check_canaries("q4a_blk4_mat.x")?;
            y_guard.check_canaries("q4a_blk4_mat.y")?;
            y_i8_guard.check_canaries("q4a_blk4_i8_mat.y")?;

            // Clean-room scalar oracle: exact dequant (q * s + z) dotted with x.
            for t in 0..n {
                for rb in 0..nb {
                    for r4 in 0..4 {
                        let r = rb * 4 + r4;
                        let mut acc = 0.0f64;
                        for g in 0..NG {
                            let s_idx = (rb * NG + g) * 4 + r4;
                            let ws = f16_to_f32(f32_to_f16(w_scales[s_idx])) as f64;
                            let wz = f16_to_f32(f32_to_f16(w_zeros[s_idx])) as f64;
                            let q_src = (rb * NG + g) * 256 + r4 * 64;
                            for k in 0..64 {
                                let w_val = (w_q[q_src + k] as f64) * ws + wz;
                                acc += w_val * (x[t * IN + g * 64 + k] as f64);
                            }
                        }
                        // Exact scalar oracle for signed i8 activation quantization:
                        let max_abs_x = x[t * IN..(t + 1) * IN].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                        let x_sc = max_abs_x / 127.0;
                        let inv_x = if x_sc > 0.0 { x_sc.recip() } else { 0.0 };
                        let mut acc_i8 = 0.0f64;
                        for g in 0..NG {
                            let s_idx = (rb * NG + g) * 4 + r4;
                            let ws = f16_to_f32(f32_to_f16(w_scales[s_idx])) as f64;
                            let wz = f16_to_f32(f32_to_f16(w_zeros[s_idx])) as f64;
                            let q_src = (rb * NG + g) * 256 + r4 * 64;
                            let mut gdot_i8 = 0i64;
                            let mut gsum_x = 0.0f64;
                            for k in 0..64 {
                                let xv = x[t * IN + g * 64 + k];
                                gsum_x += xv as f64;
                                let xq = (xv * inv_x).round_ties_even().clamp(-127.0, 127.0) as i64;
                                gdot_i8 += (w_q[q_src + k] as i64) * xq;
                            }
                            acc_i8 += (gdot_i8 as f64) * ws * (x_sc as f64) + gsum_x * wz;
                        }
                        check_close(y_guard.as_slice()[t * out_dim + r], acc as f32, 2e-2, 2e-3, "q4a_blk4_mat")?;
                        check_close(y_i8_guard.as_slice()[t * out_dim + r], acc_i8 as f32, 5e-3, 1e-3, "q4a_blk4_i8_mat_exact")?;
                        check_close(y_i8_guard.as_slice()[t * out_dim + r], acc as f32, 0.75, 5e-2, "q4a_blk4_i8_mat_f64")?;
                    }
                }
            }
            Ok(())
        },
    );
    report.assert_passed();
}

#[cfg(feature = "c3-small-1w")]
#[test]
fn ephyra_q12_g64_mat_bias_canary_differential() {
    let report = check(
        &pbt_cfg(80, 0xC3_0011),
        |g: &mut Source| {
            let n = [1, 2, 3, 5, 8][g.int(0..=4)];
            let in_dim = [64, 128][g.int(0..=1)];
            let total_rows = 12usize;
            let row_off = [0, 4, 8][g.int(0..=2)];
            let out_dim = [4, total_rows - row_off][g.int(0..=1)];
            let add = g.bool_with(0.5);
            let ng = in_dim / 64;
            let w_scales: Vec<f32> = (0..(total_rows * ng)).map(|_| gen_f32_range(g, 0.0005, 0.01)).collect();
            let w_q: Vec<i16> = (0..(total_rows * in_dim)).map(|_| g.int(-2047i16..=2047i16)).collect();
            let bias = gen_f32_vec(g, total_rows, -1.0, 1.0);
            let x = gen_f32_vec(g, n * in_dim, -2.0, 2.0);
            let y_init = gen_f32_vec(g, n * out_dim, -1.0, 1.0);
            (n, in_dim, total_rows, row_off, out_dim, add, w_scales, w_q, bias, x, y_init)
        },
        |(n, in_dim, total_rows, row_off, out_dim, add, w_scales, w_q, bias, x, y_init)| -> Result<(), String> {
            let ng = in_dim / 64;
            let mut s_bytes = Vec::with_capacity(total_rows * ng * 2);
            let mut lo_bytes = Vec::with_capacity(total_rows * ng * 64);
            let mut hi_bytes = Vec::with_capacity(total_rows * ng * 32);
            for r in 0..total_rows {
                for g in 0..ng {
                    s_bytes.extend_from_slice(&f32_to_f16(w_scales[r * ng + g]).to_le_bytes());
                    let base = r * in_dim + g * 64;
                    let mut u = [0u16; 64];
                    for k in 0..64 {
                        u[k] = (w_q[base + k] as i32 + 2048) as u16;
                        lo_bytes.push((u[k] & 0xFF) as u8);
                    }
                    for k in 0..16 {
                        hi_bytes.push(((u[k] >> 8) as u8) | (((u[16 + k] >> 8) as u8) << 4));
                    }
                    for k in 0..16 {
                        hi_bytes.push(((u[32 + k] >> 8) as u8) | (((u[48 + k] >> 8) as u8) << 4));
                    }
                }
            }
            let b_bytes = pack_f32_le_bytes(&bias);
            let b_off = s_bytes.len() + lo_bytes.len() + hi_bytes.len();
            let mut blob = Vec::with_capacity(b_off + b_bytes.len());
            blob.extend_from_slice(&s_bytes);
            blob.extend_from_slice(&lo_bytes);
            blob.extend_from_slice(&hi_bytes);
            blob.extend_from_slice(&b_bytes);

            let w_guard = GuardedBuf::new_u8(&blob);
            let x_guard = GuardedBuf::new_f32(&x);
            let mut y_guard = GuardedBuf::new_f32(&y_init);

            small_1w::q12_g64_mat_bias(
                w_guard.as_slice(),
                0,
                b_off,
                in_dim,
                total_rows,
                row_off,
                out_dim,
                x_guard.as_slice(),
                n,
                y_guard.as_mut_slice(),
                add,
            );
            w_guard.check_canaries("q12_g64_mat_bias.w")?;
            x_guard.check_canaries("q12_g64_mat_bias.x")?;
            y_guard.check_canaries("q12_g64_mat_bias.y")?;

            for t in 0..n {
                for r in 0..out_dim {
                    let gr = row_off + r;
                    let mut acc = bias[gr] as f64;
                    for g in 0..ng {
                        let ws = f16_to_f32(f32_to_f16(w_scales[gr * ng + g])) as f64;
                        let base = gr * in_dim + g * 64;
                        let mut gdot = 0.0f64;
                        for k in 0..64 {
                            gdot += (w_q[base + k] as f64) * (x[t * in_dim + g * 64 + k] as f64);
                        }
                        acc += gdot * ws;
                    }
                    let want = if add { y_init[t * out_dim + r] + acc as f32 } else { acc as f32 };
                    check_close(y_guard.as_slice()[t * out_dim + r], want, 3e-4, 3e-4, "q12_g64_mat_bias")?;
                }
            }
            Ok(())
        },
    );
    report.assert_passed();
}

#[cfg(feature = "c3-small-1w")]
#[test]
fn ephyra_fwht64_orthogonal_and_matches_hadamard_matrix() {
    let report = check(
        &pbt_cfg(100, 0xC3_0012),
        |g: &mut Source| -> [f32; 64] { std::array::from_fn(|_| gen_f32_range(g, -10.0, 10.0)) },
        |x| -> Result<(), String> {
            let mut y = [0.0f32; 64];
            let mut z = [0.0f32; 64];
            small_1w::fwht64_group(&x, &mut y);
            small_1w::fwht64_group(&y, &mut z);
            // Involution: H_64 * (H_64 * x) == x
            for i in 0..64 {
                check_close(z[i], x[i], 2e-5, 2e-5, "fwht64_involution")?;
            }
            // Exact clean-room H_64 matrix multiply: H[i, j] = (-1)^popcnt(i & j) / 8
            for i in 0usize..64 {
                let mut acc = 0.0f64;
                for j in 0usize..64 {
                    let sign = if ((i & j).count_ones() & 1) == 0 { 1.0 } else { -1.0 };
                    acc += sign * (x[j] as f64);
                }
                check_close(y[i], (acc * 0.125) as f32, 2e-5, 2e-5, "fwht64_matrix")?;
            }
            Ok(())
        },
    );
    report.assert_passed();
}

#[cfg(feature = "c3-small-agg")]
#[test]
fn ephyra_agg_q8_2u7_t8_and_f32_3tok_canary_differential() {
    const IN: usize = 128;
    const NG: usize = IN / 64;

    let report = check(
        &pbt_cfg(100, 0xC3_0020),
        |g: &mut Source| {
            let n = [1, 2, 3, 4, 5, 7, 8, 12, 16][g.int(0..=8)];
            let nb = [1, 2, 3, 4][g.int(0..=3)];
            let out_dim = nb * 4;
            let x = gen_f32_vec(g, n * IN, -3.0, 3.0);
            let w_scales: Vec<f32> = (0..(nb * NG * 4)).map(|_| gen_f32_range(g, 0.002, 0.05)).collect();
            let w_q: Vec<i8> = (0..(nb * NG * 256)).map(|_| g.int(-127i8..=127i8)).collect();
            (n, nb, out_dim, x, w_scales, w_q)
        },
        |(n, nb, out_dim, x, w_scales, w_q)| -> Result<(), String> {
            let blk_bytes = NG * 264;
            let mut w_blob = vec![0u8; nb * blk_bytes];
            let mut sum_w = vec![0i16; nb * NG * 4];
            for rb in 0..nb {
                let blk = &mut w_blob[rb * blk_bytes..(rb + 1) * blk_bytes];
                for g in 0..NG {
                    for r4 in 0..4 {
                        let s_idx = (rb * NG + g) * 4 + r4;
                        let h = f32_to_f16(w_scales[s_idx]);
                        blk[g * 8 + r4 * 2..g * 8 + r4 * 2 + 2].copy_from_slice(&h.to_le_bytes());
                        let q_src = (rb * NG + g) * 256 + r4 * 64;
                        let q_dst = NG * 8 + g * 256 + r4 * 64;
                        let mut acc_i32 = 0i32;
                        for k in 0..64 {
                            let qv = w_q[q_src + k];
                            blk[q_dst + k] = qv as u8;
                            acc_i32 += qv as i32;
                        }
                        sum_w[s_idx] = acc_i32 as i16;
                    }
                }
            }

            let w_guard = GuardedBuf::new_u8(&w_blob);
            let sw_guard = GuardedBuf::new_i16(&sum_w);
            let x_guard = GuardedBuf::new_f32(&x);
            let mut y_guard = GuardedBuf::zeros_f32(n * out_dim);

            let mut qt = QuantTile::new();
            qt.prepare_u7(IN, x_guard.as_slice(), n);
            small_agg::q8_blk4_2u7_t8_mat::<IN>(
                w_guard.as_slice(),
                0,
                sw_guard.as_slice(),
                0,
                out_dim,
                &qt,
                n,
                y_guard.as_mut_slice(),
            );

            w_guard.check_canaries("q8_2u7_t8.w")?;
            sw_guard.check_canaries("q8_2u7_t8.sw")?;
            x_guard.check_canaries("q8_2u7_t8.x")?;
            y_guard.check_canaries("q8_2u7_t8.y")?;

            for t in 0..n {
                for rb in 0..nb {
                    for r4 in 0..4 {
                        let r = rb * 4 + r4;
                        let mut acc = 0.0f64;
                        for g in 0..NG {
                            let s_idx = (rb * NG + g) * 4 + r4;
                            let ws = f16_to_f32(f32_to_f16(w_scales[s_idx])) as f64;
                            let q_src = (rb * NG + g) * 256 + r4 * 64;
                            let mut gdot = 0.0f64;
                            for k in 0..64 {
                                gdot += (w_q[q_src + k] as f64) * (x[t * IN + g * 64 + k] as f64);
                            }
                            acc += gdot * ws;
                        }
                        check_close(y_guard.as_slice()[t * out_dim + r], acc as f32, 2e-2, 2e-3, "q8_2u7_t8")?;
                    }
                }
            }
            Ok(())
        },
    );
    report.assert_passed();

    let report2 = check(
        &pbt_cfg(80, 0xC3_0021),
        |g: &mut Source| {
            let in_dim = [64, 128][g.int(0..=1)];
            let out_dim = [5, 13, 103][g.int(0..=2)];
            let add = g.bool_with(0.5);
            let w_f32 = gen_f32_vec(g, out_dim * in_dim, -2.0, 2.0);
            let bias = gen_f32_vec(g, out_dim, -1.0, 1.0);
            let x = gen_f32_vec(g, 3 * in_dim, -2.0, 2.0);
            let y_init = gen_f32_vec(g, 3 * out_dim, -1.0, 1.0);
            (in_dim, out_dim, add, w_f32, bias, x, y_init)
        },
        |(in_dim, out_dim, add, w_f32, bias, x, y_init)| -> Result<(), String> {
            let mut b_bytes = Vec::with_capacity(out_dim * 4);
            for &b in &bias {
                b_bytes.extend_from_slice(&b.to_le_bytes());
            }
            let w_guard = GuardedBuf::new_f32(&w_f32);
            let b_guard = GuardedBuf::new_u8(&b_bytes);
            let x_guard = GuardedBuf::new_f32(&x);
            let mut y_guard = GuardedBuf::new_f32(&y_init);

            small_agg::f32_mat_bias_3tok(
                w_guard.as_slice(),
                b_guard.as_slice(),
                0,
                in_dim,
                out_dim,
                x_guard.as_slice(),
                y_guard.as_mut_slice(),
                add,
            );

            w_guard.check_canaries("f32_3tok.w")?;
            b_guard.check_canaries("f32_3tok.b")?;
            x_guard.check_canaries("f32_3tok.x")?;
            y_guard.check_canaries("f32_3tok.y")?;

            for t in 0..3 {
                for r in 0..out_dim {
                    let mut acc = bias[r] as f64;
                    for k in 0..in_dim {
                        acc += (w_f32[r * in_dim + k] as f64) * (x[t * in_dim + k] as f64);
                    }
                    let want = if add { y_init[t * out_dim + r] + acc as f32 } else { acc as f32 };
                    check_close(y_guard.as_slice()[t * out_dim + r], want, 2e-4, 2e-4, "f32_3tok")?;
                }
            }
            Ok(())
        },
    );
    report2.assert_passed();
}

#[cfg(feature = "c3-small-agg")]
#[test]
fn ephyra_agg_handoff_malformed_rejection() {
    let mut s = small_agg::AggScratch::new();
    let mut out = vec![0.0f32; MAX_TARGETS * 3 * Q];
    let dummy_w = vec![0u8; 64]; // wrong weight len
    assert!(!small_agg::run_agg_sidecar(&dummy_w, b"C3AGG001", &mut s, &mut out));

    let report = check(
        &pbt_cfg(60, 0xC3_0022),
        |g: &mut Source| {
            let len = g.int(0usize..=64usize);
            let mut buf = vec![0u8; len];
            for b in &mut buf {
                *b = g.int(0u8..=255u8);
            }
            if len >= 8 && g.bool_with(0.5) {
                buf[0..8].copy_from_slice(small_agg::AGG_HANDOFF_MAGIC);
            }
            buf
        },
        |buf| -> Result<(), String> {
            // Any truncated/random buffer must be rejected cleanly without panicking.
            if small_agg::run_agg_sidecar(&dummy_w, &buf, &mut s, &mut out) {
                return Err("expected malformed agg handoff to be rejected".into());
            }
            Ok(())
        },
    );
    report.assert_passed();
}
