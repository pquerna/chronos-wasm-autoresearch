//! One f32 scale per output row (stored in a separate scale plane), then
//! row-major signed i8 weights or biased nibbles, padded to 32 values.
use std::arch::wasm32::*;

pub(crate) struct Reader<'a> {
    pub bytes: &'a [u8],
    pub pos: usize,
}

impl Reader<'_> {
    pub fn take(&mut self, n: usize) -> Option<&[u8]> {
        let end = self.pos.checked_add(n)?;
        let result = self.bytes.get(self.pos..end)?;
        self.pos = end;
        Some(result)
    }

    pub fn vector(&mut self, n: usize) -> Option<Vec<f32>> {
        self.take(n * 4)?
            .chunks_exact(4)
            .map(|b| {
                let x = f32::from_le_bytes(b.try_into().unwrap());
                x.is_finite().then_some(x)
            })
            .collect()
    }
}

pub(crate) struct Matrix {
    start: usize,
    bits: u8,
    input: usize,
    output: usize,
}

const MAX_WIDTH: usize = 3072;

impl Matrix {
    pub fn read(r: &mut Reader, input: usize, output: usize) -> Option<Self> {
        let [bits, 0, 0, 0] = *r.take(4)? else {
            return None;
        };
        if !matches!(bits, 4 | 8) || !(1..=MAX_WIDTH).contains(&input) {
            return None;
        }
        let start = r.pos;
        let stride = input.next_multiple_of(32) * bits as usize / 8;
        r.take((4 + stride) * output)?;
        Some(Self {
            start,
            bits,
            input,
            output,
        })
    }

    pub fn mul(&self, weights: &[u8], x: &[f32], n: usize, y: &mut [f32], scratch: &mut Quantized) {
        scratch.prepare(&x[..n * self.input], self.input);
        self.mul_prepared(weights, y, scratch, 0);
    }

    /// Reuse a prepared input on projections of the same rows and width.
    /// `first` skips context rows when only future queries are needed.
    pub fn mul_prepared(&self, weights: &[u8], y: &mut [f32], x: &Quantized, first: usize) {
        let padded = self.input.next_multiple_of(32);
        let x = Rows {
            values: &x.values[first * padded..],
            scales: &x.scales[first..],
        };
        assert_eq!(x.values.len(), x.scales.len() * padded);
        // Keep integer accumulation within i32, even at maximum quantized values:
        // 3072 * 4095 * 127 < 2^31. Scale after integer reduction.
        if self.bits == 8 {
            self.mul_impl::<8>(weights, y, &x);
        } else {
            self.mul_impl::<4>(weights, y, &x);
        }
    }

    fn mul_impl<const BITS: usize>(&self, weights: &[u8], y: &mut [f32], x: &Rows) {
        let n = x.scales.len();
        let padded = self.input.next_multiple_of(32);
        let stride = padded * BITS / 8;
        let weights = &weights[self.start..self.start + self.output * (stride + 4)];
        let (scales, weights) = weights.split_at(self.output * 4);
        let y = &mut y[..n * self.output];
        for token in (0..n).step_by(8) {
            let out = &mut y[token * self.output..];
            match n - token {
                1 => self.tile::<BITS, 1>(weights, scales, stride, padded, token, out, x),
                2 => self.tile::<BITS, 2>(weights, scales, stride, padded, token, out, x),
                3 => self.tile::<BITS, 3>(weights, scales, stride, padded, token, out, x),
                4 => self.tile::<BITS, 4>(weights, scales, stride, padded, token, out, x),
                5 => self.tile::<BITS, 5>(weights, scales, stride, padded, token, out, x),
                6 => self.tile::<BITS, 6>(weights, scales, stride, padded, token, out, x),
                7 => self.tile::<BITS, 7>(weights, scales, stride, padded, token, out, x),
                _ => self.tile::<BITS, 8>(weights, scales, stride, padded, token, out, x),
            }
        }
    }

    fn tile<const BITS: usize, const TOKENS: usize>(
        &self,
        weights: &[u8],
        scales: &[u8],
        stride: usize,
        padded: usize,
        token: usize,
        y: &mut [f32],
        x: &Rows,
    ) {
        let x_scales: &[f32; TOKENS] = x.scales[token..token + TOKENS].try_into().unwrap();
        let inputs = &x.values[token * padded..(token + TOKENS) * padded];
        for (row, (block, scale)) in weights
            .chunks_exact(stride)
            .zip(scales.chunks_exact(4))
            .enumerate()
        {
            let scale = f32::from_le_bytes(scale.try_into().unwrap());
            // SAFETY: inputs has TOKENS valid rows padded to 32 columns, and
            // block contains exactly padded * BITS / 8 bytes.
            let dots = unsafe {
                dot_tile::<BITS, TOKENS>(block.as_ptr(), inputs.as_ptr(), padded, padded)
            };
            for k in 0..TOKENS {
                y[k * self.output + row] = (dots[k] as f32 * scale) * x_scales[k];
            }
        }
    }
}

/// For an exact sparse input (such as after ReLU), weight panels are stored
/// as [output block of 32][input pair][output lane][input in pair]. Scale
/// and quantization match the corresponding dense eight-bit matrix.
pub(crate) struct SparseMatrix(Matrix);

impl SparseMatrix {
    pub fn read(r: &mut Reader, input: usize, output: usize) -> Option<Self> {
        let matrix = Matrix::read(r, input, output)?;
        (matrix.bits == 8 && input.is_multiple_of(32) && output.is_multiple_of(32))
            .then_some(Self(matrix))
    }

    pub fn mul(&self, bytes: &[u8], x: &[f32], n: usize, y: &mut [f32], q: &mut Quantized) {
        let m = &self.0;
        q.prepare(&x[..n * m.input], m.input);
        let bytes = &bytes[m.start..m.start + m.output * (m.input + 4)];
        let (scales, weights) = bytes.split_at(m.output * 4);
        let mut active = Vec::with_capacity(m.input / 2);
        for ((row, &gain), out) in q
            .values
            .chunks_exact(m.input)
            .zip(&q.scales)
            .zip(y.chunks_exact_mut(m.output))
        {
            active.clear();
            for (index, pair) in row.chunks_exact(2).enumerate() {
                let [a, b] = [pair[0], pair[1]];
                // Little-endian i16 lanes [a, b]. Skip only when both are zero.
                let packed = i32::from(a as u16) | (i32::from(b) << 16);
                if packed != 0 {
                    active.push((index * 64, packed));
                }
            }
            for (i, panel) in weights.chunks_exact(m.input * 32).enumerate() {
                let out = &mut out[i * 32..][..32];
                let scale = &scales[i * 128..][..128];
                let mut acc = [i32x4_splat(0); 8];
                for &(offset, packed) in &active {
                    let lanes = i32x4_splat(packed);
                    for (j, pair) in acc.chunks_exact_mut(2).enumerate() {
                        // SAFETY: offset identifies one valid 64-byte input
                        // pair in the panel; j reads one of four SIMD blocks.
                        let w = unsafe { v128_load(panel.as_ptr().add(offset + j * 16).cast()) };
                        pair[0] =
                            i32x4_add(pair[0], i32x4_dot_i16x8(i16x8_extend_low_i8x16(w), lanes));
                        pair[1] =
                            i32x4_add(pair[1], i32x4_dot_i16x8(i16x8_extend_high_i8x16(w), lanes));
                    }
                }
                for (j, v) in acc.into_iter().enumerate() {
                    // SAFETY: j spans exactly eight nonoverlapping SIMD
                    // blocks, all in both the scale and output slices.
                    unsafe {
                        let wscale = v128_load(scale.as_ptr().add(j * 16).cast());
                        let value =
                            f32x4_mul(f32x4_mul(f32x4_convert_i32x4(v), wscale), f32x4_splat(gain));
                        v128_store(out.as_mut_ptr().add(j * 4).cast(), value);
                    }
                }
            }
        }
    }
}

struct Rows<'a> {
    values: &'a [i16],
    scales: &'a [f32],
}

#[derive(Default)]
pub(crate) struct Quantized {
    values: Vec<i16>,
    scales: Vec<f32>,
}

impl Quantized {
    pub(crate) fn prepare(&mut self, x: &[f32], width: usize) {
        let padded = width.next_multiple_of(32);
        let tokens = x.len() / width;
        self.values.resize(tokens * padded, 0);
        self.scales.resize(tokens, 0.0);
        for ((row, dst), scale) in x
            .chunks_exact(width)
            .zip(self.values.chunks_exact_mut(padded))
            .zip(&mut self.scales)
        {
            *scale = quantize_row(row, &mut dst[..width]);
            dst[width..].fill(0);
        }
    }
}

fn quantize_row(row: &[f32], dst: &mut [i16]) -> f32 {
    assert_eq!(row.len(), dst.len());
    assert_eq!(row.len() % 16, 0);
    let mut maxima = [f32x4_splat(0.0); 4];
    for offset in (0..row.len()).step_by(16) {
        for (i, max) in maxima.iter_mut().enumerate() {
            // SAFETY: all four lanes are in the current 16-element block.
            let value = unsafe { v128_load(row.as_ptr().add(offset + i * 4).cast()) };
            *max = f32x4_max(*max, f32x4_abs(value));
        }
    }
    let v = f32x4_max(
        f32x4_max(maxima[0], maxima[1]),
        f32x4_max(maxima[2], maxima[3]),
    );
    let max = f32x4_extract_lane::<0>(v)
        .max(f32x4_extract_lane::<1>(v))
        .max(f32x4_extract_lane::<2>(v))
        .max(f32x4_extract_lane::<3>(v));
    let scale = max / 4095.0;
    let mul = f32x4_splat(if scale > 0.0 { scale.recip() } else { 0.0 });
    for offset in (0..row.len()).step_by(8) {
        // SAFETY: each iteration reads and writes exactly eight elements.
        unsafe {
            let base = row.as_ptr().add(offset);
            let a = v128_load(base.cast());
            let b = v128_load(base.add(4).cast());
            let a = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(a, mul)));
            let b = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(b, mul)));
            v128_store(
                dst.as_mut_ptr().add(offset).cast(),
                i16x8_narrow_i32x4(a, b),
            );
        }
    }
    scale
}

#[inline(always)]
unsafe fn dot_tile<const BITS: usize, const TOKENS: usize>(
    weights: *const u8,
    x: *const i16,
    stride: usize,
    width: usize,
) -> [i32; TOKENS] {
    unsafe {
        let mut acc = [i32x4_splat(0); TOKENS];
        for offset in (0..width).step_by(32) {
            let a = v128_load(weights.add(offset * BITS / 8).cast());
            let (a, b) = if BITS == 8 {
                (a, v128_load(weights.add(offset + 16).cast()))
            } else {
                (
                    i8x16_sub(v128_and(a, i8x16_splat(15)), i8x16_splat(8)),
                    i8x16_sub(u8x16_shr(a, 4), i8x16_splat(8)),
                )
            };
            let w0 = i16x8_extend_low_i8x16(a);
            let w1 = i16x8_extend_high_i8x16(a);
            let w2 = i16x8_extend_low_i8x16(b);
            let w3 = i16x8_extend_high_i8x16(b);
            for (k, acc) in acc.iter_mut().enumerate() {
                let p = x.add(k * stride + offset);
                let d0 = i32x4_dot_i16x8(w0, v128_load(p.cast()));
                let d1 = i32x4_dot_i16x8(w1, v128_load(p.add(8).cast()));
                let d2 = i32x4_dot_i16x8(w2, v128_load(p.add(16).cast()));
                let d3 = i32x4_dot_i16x8(w3, v128_load(p.add(24).cast()));
                *acc = i32x4_add(*acc, i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3)));
            }
        }
        acc.map(|v| {
            i32x4_extract_lane::<0>(v)
                + i32x4_extract_lane::<1>(v)
                + i32x4_extract_lane::<2>(v)
                + i32x4_extract_lane::<3>(v)
        })
    }
}
