//! Narrow matrix format: row-major, independently scaled groups of up to 128
//! inputs, padded to 32 values. Each group has f32 scale and signed i8 weights
//! (or unsigned nibbles biased by 8, stored as two 16-lane halves).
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

const GROUP: usize = 128;

impl Matrix {
    pub fn read(r: &mut Reader, input: usize, output: usize) -> Option<Self> {
        let [bits, 0, 0, 0] = *r.take(4)? else {
            return None;
        };
        if !matches!(bits, 4 | 8) {
            return None;
        }
        let start = r.pos;
        let stride = input.div_ceil(GROUP) * 4 + input.next_multiple_of(32) * bits as usize / 8;
        r.take(stride * output)?;
        Some(Self {
            start,
            bits,
            input,
            output,
        })
    }

    pub fn mul(&self, weights: &[u8], x: &[f32], n: usize, y: &mut [f32], scratch: &mut Quantized) {
        scratch.prepare(&x[..n * self.input], self.input);
        // Keep integer accumulation within i32, even at maximum quantized values:
        // 128 * 32760 * 127 < 2^31. Scale each group before summing in f32.
        if self.bits == 8 {
            self.mul_impl::<8>(weights, n, y, scratch);
        } else {
            self.mul_impl::<4>(weights, n, y, scratch);
        }
    }

    fn mul_impl<const BITS: usize>(&self, weights: &[u8], n: usize, y: &mut [f32], x: &Quantized) {
        let padded = self.input.next_multiple_of(32);
        let stride = self.input.div_ceil(GROUP) * 4 + padded * BITS / 8;
        let weights = &weights[self.start..self.start + self.output * stride];
        let y = &mut y[..n * self.output];
        for token in (0..n).step_by(4) {
            let count = (n - token).min(4);
            for (row, bytes) in weights.chunks_exact(stride).enumerate() {
                let mut sums = [0.0; 4];
                let mut cursor = 0;
                for group in (0..padded).step_by(GROUP) {
                    let width = (padded - group).min(GROUP);
                    let scale = f32::from_le_bytes(bytes[cursor..cursor + 4].try_into().unwrap());
                    cursor += 4;
                    let block = &bytes[cursor..cursor + width * BITS / 8];
                    cursor += block.len();
                    // SAFETY: the input buffer is zero-padded to 32 lanes and has
                    // four addressable rows, including the tail tile. The weight
                    // block has exactly width * BITS / 8 bytes. All loads are unaligned.
                    let dots = unsafe {
                        dot_tile::<BITS>(
                            block.as_ptr(),
                            x.values.as_ptr().add(token * padded + group),
                            padded,
                            width,
                        )
                    };
                    for k in 0..count {
                        sums[k] += dots[k] as f32 * scale;
                    }
                }
                for k in 0..count {
                    y[(token + k) * self.output + row] = sums[k] * x.scales[token + k];
                }
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct Quantized {
    values: Vec<i16>,
    scales: Vec<f32>,
}

impl Quantized {
    fn prepare(&mut self, x: &[f32], width: usize) {
        let padded = width.next_multiple_of(32);
        let tokens = x.len() / width;
        self.values.resize(tokens.next_multiple_of(4) * padded, 0);
        self.scales.resize(tokens, 0.0);
        for ((row, dst), scale) in x
            .chunks_exact(width)
            .zip(self.values.chunks_exact_mut(padded))
            .zip(&mut self.scales)
        {
            let max = row.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
            *scale = max / 32760.0;
            // Using division only for the reciprocal keeps conversion cheap.
            let mul = if *scale > 0.0 { scale.recip() } else { 0.0 };
            for (a, b) in dst.iter_mut().zip(row) {
                *a = (*b * mul).round() as i16;
            }
            dst[width..].fill(0);
        }
        self.values[tokens * padded..].fill(0);
    }
}

#[inline(always)]
unsafe fn dot_tile<const BITS: usize>(
    weights: *const u8,
    x: *const i16,
    stride: usize,
    width: usize,
) -> [i32; 4] {
    unsafe {
        let mut acc = [i32x4_splat(0); 4];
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
            for k in 0..4 {
                let p = x.add(k * stride + offset);
                let d0 = i32x4_dot_i16x8(w0, v128_load(p.cast()));
                let d1 = i32x4_dot_i16x8(w1, v128_load(p.add(8).cast()));
                let d2 = i32x4_dot_i16x8(w2, v128_load(p.add(16).cast()));
                let d3 = i32x4_dot_i16x8(w3, v128_load(p.add(24).cast()));
                acc[k] = i32x4_add(acc[k], i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3)));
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
