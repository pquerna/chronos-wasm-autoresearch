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
    #[cfg(feature = "float-matrices")]
    expanded: Option<Vec<u8>>,
    #[cfg(feature = "short-fp32")]
    exact: Option<ExactMatrix>,
}

#[cfg(feature = "short-fp32")]
struct ExactMatrix {
    dictionary: Vec<u16>,
    tree: Vec<[i32; 2]>,
    offsets: Vec<usize>,
    width: usize,
    indices_start: usize,
    low_start: usize,
}

#[cfg(feature = "short-fp32")]
impl ExactMatrix {
    fn read(r: &mut Reader, width: usize, rows: usize) -> Option<Self> {
        let [maximum, 0, 0, 0] = *r.take(4)? else {
            return None;
        };
        let size = u32::from_le_bytes(r.take(4)?.try_into().ok()?) as usize;
        if size == 0 || size > 65536 || maximum > 32 {
            return None;
        }
        let dictionary = r
            .take(size * 2)?
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        let lengths = r.take(size)?.to_vec();
        if lengths.iter().copied().max()? != maximum
            || (size > 1 && lengths.contains(&0))
            || (size == 1 && maximum != 0)
        {
            return None;
        }
        let mut tree = Vec::new();
        if size > 1 {
            tree.push([i32::MIN; 2]);
            let mut order: Vec<usize> = (0..size).collect();
            order.sort_by_key(|&i| (lengths[i], i));
            let (mut code, mut previous) = (0u64, 0u8);
            for i in order {
                let length = lengths[i];
                code <<= length - previous;
                if code >= (1u64 << length) {
                    return None;
                }
                let mut node = 0;
                for depth in (0..length).rev() {
                    let branch = ((code >> depth) & 1) as usize;
                    let child = tree[node][branch];
                    if depth == 0 {
                        if child != i32::MIN {
                            return None;
                        }
                        tree[node][branch] = -(i as i32) - 1;
                    } else if child == i32::MIN {
                        let next = tree.len();
                        tree.push([i32::MIN; 2]);
                        tree[node][branch] = next as i32;
                        node = next;
                    } else if child < 0 {
                        return None;
                    } else {
                        node = child as usize;
                    }
                }
                code += 1;
                previous = length;
            }
            if tree.iter().any(|node| node.contains(&i32::MIN)) {
                return None;
            }
        }
        let offsets: Vec<usize> = r
            .take((rows + 1) * 4)?
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
            .collect();
        if offsets[0] != 0 || offsets.windows(2).any(|p| p[0] > p[1]) {
            return None;
        }
        let indices_start = r.pos;
        r.take(*offsets.last()?)?;
        let low_start = r.pos;
        r.take(width * rows * 2)?;
        Some(Self {
            dictionary,
            tree,
            offsets,
            width,
            indices_start,
            low_start,
        })
    }

    fn decode_row(&self, bytes: &[u8], row: usize, dst: &mut [f32]) {
        let mut bit = self.offsets[row] * 8;
        let end = self.offsets[row + 1] * 8;
        for (j, value) in dst.iter_mut().enumerate() {
            let mut code = 0;
            if !self.tree.is_empty() {
                let mut node = 0;
                loop {
                    assert!(bit < end, "Invalid exact-weight bitstream");
                    let branch = ((bytes[self.indices_start + bit / 8] >> (bit % 8)) & 1) as usize;
                    bit += 1;
                    let child = self.tree[node][branch];
                    if child < 0 {
                        code = (-child - 1) as usize;
                        break;
                    }
                    node = child as usize;
                }
            }
            let pos = self.low_start + 2 * (row * self.width + j);
            let low = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            *value = f32::from_bits((u32::from(self.dictionary[code]) << 16) | u32::from(low));
        }
    }
}

const MAX_WIDTH: usize = 3072;

impl Matrix {
    pub fn read(r: &mut Reader, input: usize, output: usize) -> Option<Self> {
        let [bits, 0, 0, 0] = *r.take(4)? else {
            return None;
        };
        if !(matches!(bits, 4 | 8) || (cfg!(feature = "float-matrices") && matches!(bits, 16 | 32)))
            || !(1..=MAX_WIDTH).contains(&input)
        {
            return None;
        }
        let start = r.pos;
        let stride = input.next_multiple_of(32) * bits as usize / 8;
        r.take((if bits >= 16 { stride } else { 4 + stride }) * output)?;
        #[cfg(feature = "short-fp32")]
        let exact = if bits == 8 {
            Some(ExactMatrix::read(r, input.next_multiple_of(32), output)?)
        } else {
            None
        };
        #[cfg(feature = "float-matrices")]
        let expanded = if bits == 16 {
            // Diagnostic-only eager expansion avoids per-MAC half decoding.
            // This intentionally increases actual resident memory and must
            // not be described as an inference-memory compression benefit.
            Some(
                r.bytes[start..r.pos]
                    .chunks_exact(2)
                    .flat_map(|b| half_to_float(u16::from_le_bytes([b[0], b[1]])).to_le_bytes())
                    .collect(),
            )
        } else {
            None
        };
        Some(Self {
            start,
            bits,
            input,
            output,
            #[cfg(feature = "float-matrices")]
            expanded,
            #[cfg(feature = "short-fp32")]
            exact,
        })
    }

    pub fn mul(&self, weights: &[u8], x: &[f32], n: usize, y: &mut [f32], scratch: &mut Quantized) {
        scratch.prepare(&x[..n * self.input], self.input);
        self.mul_prepared(weights, y, scratch, 0);
    }

    /// Reuse a prepared input on projections of the same rows and width.
    /// `first` skips context rows when only future queries are needed.
    pub fn mul_prepared(&self, weights: &[u8], y: &mut [f32], x: &Quantized, first: usize) {
        #[cfg(feature = "short-fp32")]
        if x.exact && self.mul_exact(weights, &x.floats[first * self.input..], y) {
            return;
        }
        #[cfg(feature = "float-matrices")]
        if self.bits >= 16 {
            if cfg!(feature = "diagnostic-fp32") || x.uses_exact() {
                self.mul_float(weights, &x.floats[first * self.input..], y);
            } else {
                // Weight-only output-embedding ablation: preserve exactly
                // the incumbent's quantized activation values and scales.
                let padded = self.input.next_multiple_of(32);
                let values: Vec<f32> = x
                    .values
                    .chunks_exact(padded)
                    .zip(&x.scales)
                    .skip(first)
                    .flat_map(|(row, &scale)| {
                        row[..self.input].iter().map(move |&v| f32::from(v) * scale)
                    })
                    .collect();
                self.mul_float(weights, &values, y);
            }
            return;
        }
        #[cfg(feature = "float-activations")]
        if self.bits == 8 {
            self.mul_float_activations(weights, &x.floats[first * self.input..], y);
            return;
        }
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

    #[cfg(feature = "short-fp32")]
    fn mul_exact(&self, bytes: &[u8], x: &[f32], y: &mut [f32]) -> bool {
        let Some(exact) = &self.exact else {
            return false;
        };
        // At most one decoded weight row (12KiB) is resident. Reuse it for
        // all tokens instead of decoding every weight again for each token.
        let mut decoded = vec![0.0; self.input];
        for i in 0..self.output {
            exact.decode_row(bytes, i, &mut decoded);
            for (token, row) in x.chunks_exact(self.input).enumerate() {
                let mut sum = f32x4_splat(0.0);
                for j in (0..self.input).step_by(4) {
                    // SAFETY: both loads address four valid row values.
                    let (w, input) = unsafe {
                        (
                            v128_load(decoded.as_ptr().add(j).cast()),
                            v128_load(row.as_ptr().add(j).cast()),
                        )
                    };
                    // Preserve the original lane accumulation and reduction.
                    sum = f32x4_add(sum, f32x4_mul(w, input));
                }
                y[token * self.output + i] = f32x4_extract_lane::<0>(sum)
                    + f32x4_extract_lane::<1>(sum)
                    + f32x4_extract_lane::<2>(sum)
                    + f32x4_extract_lane::<3>(sum);
            }
        }
        true
    }

    #[cfg(feature = "float-matrices")]
    fn mul_float(&self, bytes: &[u8], x: &[f32], y: &mut [f32]) {
        let stored_stride = self.input.next_multiple_of(32) * self.bits as usize / 8;
        let (weights, stride) = match &self.expanded {
            Some(values) => (values.as_slice(), self.input.next_multiple_of(32) * 4),
            None => (
                &bytes[self.start..self.start + self.output * stored_stride],
                stored_stride,
            ),
        };
        for (row, out) in x
            .chunks_exact(self.input)
            .zip(y.chunks_exact_mut(self.output))
        {
            for (w, dst) in weights.chunks_exact(stride).zip(out) {
                let mut sum = f32x4_splat(0.0);
                for j in (0..self.input).step_by(4) {
                    // SAFETY: dimensions are multiples of four; both loads
                    // remain within the current input and weight row.
                    unsafe {
                        let values = if self.bits == 16 && self.expanded.is_none() {
                            let half = |i: usize| {
                                half_to_float(u16::from_le_bytes([w[i * 2], w[i * 2 + 1]]))
                            };
                            f32x4(half(j), half(j + 1), half(j + 2), half(j + 3))
                        } else {
                            v128_load(w.as_ptr().add(j * 4).cast())
                        };
                        sum = f32x4_add(
                            sum,
                            f32x4_mul(values, v128_load(row.as_ptr().add(j).cast())),
                        );
                    }
                }
                *dst = f32x4_extract_lane::<0>(sum)
                    + f32x4_extract_lane::<1>(sum)
                    + f32x4_extract_lane::<2>(sum)
                    + f32x4_extract_lane::<3>(sum);
            }
        }
    }

    #[cfg(feature = "float-activations")]
    fn mul_float_activations(&self, bytes: &[u8], x: &[f32], y: &mut [f32]) {
        let padded = self.input.next_multiple_of(32);
        let bytes = &bytes[self.start..self.start + self.output * (4 + padded)];
        let (scales, weights) = bytes.split_at(self.output * 4);
        for (row, out) in x
            .chunks_exact(self.input)
            .zip(y.chunks_exact_mut(self.output))
        {
            for (i, (w, dst)) in weights.chunks_exact(padded).zip(out).enumerate() {
                let scale = f32x4_splat(f32::from_le_bytes(
                    scales[i * 4..i * 4 + 4].try_into().unwrap(),
                ));
                let mut sum = f32x4_splat(0.0);
                for j in (0..self.input).step_by(4) {
                    let values = f32x4(
                        w[j] as i8 as f32,
                        w[j + 1] as i8 as f32,
                        w[j + 2] as i8 as f32,
                        w[j + 3] as i8 as f32,
                    );
                    // SAFETY: j spans four valid input values.
                    let input = unsafe { v128_load(row.as_ptr().add(j).cast()) };
                    sum = f32x4_add(sum, f32x4_mul(f32x4_mul(values, scale), input));
                }
                *dst = f32x4_extract_lane::<0>(sum)
                    + f32x4_extract_lane::<1>(sum)
                    + f32x4_extract_lane::<2>(sum)
                    + f32x4_extract_lane::<3>(sum);
            }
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
        ((matrix.bits == 8 || (cfg!(feature = "float-matrices") && matches!(matrix.bits, 16 | 32)))
            && input.is_multiple_of(32)
            && output.is_multiple_of(32))
        .then_some(Self(matrix))
    }

    pub fn mul(&self, bytes: &[u8], x: &[f32], n: usize, y: &mut [f32], q: &mut Quantized) {
        let m = &self.0;
        #[cfg(feature = "short-fp32")]
        if q.exact && m.mul_exact(bytes, &x[..n * m.input], y) {
            return;
        }
        #[cfg(feature = "float-matrices")]
        if m.bits >= 16 {
            m.mul_float(bytes, &x[..n * m.input], y);
            return;
        }
        #[cfg(feature = "float-activations")]
        {
            self.mul_float_activations(bytes, &x[..n * m.input], y);
            return;
        }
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

#[cfg(feature = "float-activations")]
impl SparseMatrix {
    fn mul_float_activations(&self, bytes: &[u8], x: &[f32], y: &mut [f32]) {
        let m = &self.0;
        let bytes = &bytes[m.start..m.start + m.output * (m.input + 4)];
        let (scales, weights) = bytes.split_at(m.output * 4);
        for (row, out) in x.chunks_exact(m.input).zip(y.chunks_exact_mut(m.output)) {
            for (block, panel) in weights.chunks_exact(m.input * 32).enumerate() {
                for lane in (0..32).step_by(4) {
                    // SAFETY: four scales remain inside the output block.
                    let scale =
                        unsafe { v128_load(scales.as_ptr().add((block * 32 + lane) * 4).cast()) };
                    let mut sum = f32x4_splat(0.0);
                    for (j, pair) in row.chunks_exact(2).enumerate() {
                        if pair[0] == 0.0 && pair[1] == 0.0 {
                            continue;
                        }
                        // SAFETY: one input pair has exactly 64 bytes, and
                        // lane*2 identifies eight valid bytes for four outputs.
                        let w = unsafe {
                            v128_load64_zero(panel.as_ptr().add(j * 64 + lane * 2).cast())
                        };
                        let wa =
                            i8x16_shuffle::<0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6>(w, w);
                        let wb =
                            i8x16_shuffle::<1, 3, 5, 7, 1, 3, 5, 7, 1, 3, 5, 7, 1, 3, 5, 7>(w, w);
                        let a =
                            f32x4_convert_i32x4(i32x4_extend_low_i16x8(i16x8_extend_low_i8x16(wa)));
                        let b =
                            f32x4_convert_i32x4(i32x4_extend_low_i16x8(i16x8_extend_low_i8x16(wb)));
                        sum = f32x4_add(
                            sum,
                            f32x4_add(
                                f32x4_mul(f32x4_mul(a, scale), f32x4_splat(pair[0])),
                                f32x4_mul(f32x4_mul(b, scale), f32x4_splat(pair[1])),
                            ),
                        );
                    }
                    // SAFETY: each lane group covers exactly four outputs.
                    unsafe {
                        v128_store(out.as_mut_ptr().add(block * 32 + lane).cast(), sum);
                    }
                }
            }
        }
    }
}

#[cfg(feature = "float-matrices")]
fn half_to_float(bits: u16) -> f32 {
    let sign = (u32::from(bits) & 0x8000) << 16;
    let exponent = (bits >> 10) & 31;
    let fraction = u32::from(bits & 1023);
    if exponent == 0 {
        let value = fraction as f32 * (1.0 / 16777216.0);
        if sign == 0 { value } else { -value }
    } else if exponent == 31 {
        f32::from_bits(sign | 0x7f800000 | fraction << 13)
    } else {
        f32::from_bits(sign | (u32::from(exponent) + 112) << 23 | fraction << 13)
    }
}

struct Rows<'a> {
    values: &'a [i16],
    scales: &'a [f32],
}

#[derive(Default)]
pub(crate) struct Quantized {
    #[cfg(feature = "short-fp32")]
    pub(crate) exact: bool,
    values: Vec<i16>,
    scales: Vec<f32>,
    #[cfg(feature = "float-matrices")]
    floats: Vec<f32>,
}

impl Quantized {
    #[cfg(feature = "float-matrices")]
    fn uses_exact(&self) -> bool {
        #[cfg(feature = "short-fp32")]
        {
            self.exact
        }
        #[cfg(not(feature = "short-fp32"))]
        {
            false
        }
    }

    pub(crate) fn prepare(&mut self, x: &[f32], width: usize) {
        #[cfg(feature = "float-matrices")]
        {
            self.floats.clear();
            self.floats.extend_from_slice(x);
        }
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
