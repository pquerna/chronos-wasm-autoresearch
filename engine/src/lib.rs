//! Specialized WebAssembly SIMD inference engine for Amazon Chronos-3
//! (mini all-in-one & small 2-Worker sharded) and Chronos-2.
#[cfg(any(feature = "c3-mini", feature = "c3-small-front", feature = "c3-small-back", feature = "c3-small-1w", feature = "c3-small-agg"))]
#[deny(unsafe_op_in_unsafe_fn)]
mod chronos3;
#[cfg(any(feature = "c3-mini", feature = "c3-small-front", feature = "c3-small-back", feature = "c3-small-1w", feature = "c3-small-agg"))]
pub use chronos3::*;

#[cfg(all(feature = "c2edge30", not(any(feature = "c3-mini", feature = "c3-small-front", feature = "c3-small-back", feature = "c3-small-1w", feature = "c3-small-agg"))))]
mod c2edge30;
#[cfg(all(feature = "c2edge30", not(any(feature = "c3-mini", feature = "c3-small-front", feature = "c3-small-back", feature = "c3-small-1w", feature = "c3-small-agg"))))]
pub use c2edge30::*;

#[cfg(not(any(feature = "c2edge30", feature = "c3-mini", feature = "c3-small-front", feature = "c3-small-back", feature = "c3-small-1w", feature = "c3-small-agg")))]
mod legacy {
    use super::matrix::{Matrix, Quantized, Reader, SparseMatrix};
    use std::{arch::wasm32::*, cell::RefCell};

const D: usize = 768;
const FF: usize = 3072;
const PATCH: usize = 16;
const HEAD: usize = 64;
const GROUP_RANK: usize = if cfg!(feature = "full-group") { D } else { 192 };
#[cfg(not(feature = "benchmark"))]
const MAX_CONTEXT: usize = 512;
#[cfg(feature = "benchmark")]
const MAX_CONTEXT: usize = 8192;
#[cfg(not(feature = "benchmark"))]
const MAX_HORIZON: usize = 64;
#[cfg(feature = "benchmark")]
const MAX_HORIZON: usize = 1024;
const MAX_TOKENS: usize = MAX_CONTEXT / PATCH + 1 + MAX_HORIZON / PATCH;
#[cfg(not(feature = "benchmark"))]
const Q: usize = 3;
#[cfg(feature = "benchmark")]
const Q: usize = 9;
const MAX_WEIGHTS: usize = if cfg!(feature = "diagnostic-fp32") {
    512 * 1024 * 1024
} else if cfg!(feature = "full-group") {
    512 * 1024 * 1024
} else {
    108 * 1024 * 1024
};
const MIN_CONTEXT: usize = if cfg!(feature = "benchmark") { 1 } else { 16 };

struct Linear {
    w: Matrix,
    bias: Vec<f32>,
}

impl Linear {
    fn read(r: &mut Reader, input: usize, output: usize) -> Option<Self> {
        Some(Self {
            w: Matrix::read(r, input, output)?,
            bias: r.vector(output)?,
        })
    }

    fn run(&self, w: &[u8], x: &[f32], n: usize, y: &mut [f32], scratch: &mut Quantized) {
        self.w.mul(w, x, n, y, scratch);
        for row in y[..n * self.bias.len()].chunks_exact_mut(self.bias.len()) {
            add(row, &self.bias);
        }
    }
}

struct Residual {
    hidden: Linear,
    output: Linear,
    skip: Linear,
    width: usize,
}

impl Residual {
    fn read(r: &mut Reader, input: usize, output: usize) -> Option<Self> {
        Some(Self {
            hidden: Linear::read(r, input, FF)?,
            output: Linear::read(r, FF, output)?,
            skip: Linear::read(r, input, output)?,
            width: output,
        })
    }

    fn run(&self, w: &[u8], x: &[f32], n: usize, y: &mut [f32], s: &mut Scratch) {
        let hidden = &mut s.hidden[..n * FF];
        self.hidden.run(w, x, n, hidden, &mut s.quant);
        relu(hidden);
        self.output.run(w, hidden, n, y, &mut s.quant);
        let skip = &mut s.temp[..n * self.width];
        self.skip.run(w, x, n, skip, &mut s.quant);
        add(y, skip);
    }
}

struct Layer {
    time_norm: Vec<f32>,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    time_out: Matrix,
    group_norm: Vec<f32>,
    group_reduce: Matrix,
    group_expand: Matrix,
    ff_norm: Vec<f32>,
    wi: Matrix,
    wo: SparseMatrix,
}

impl Layer {
    fn read(r: &mut Reader) -> Option<Self> {
        Some(Self {
            time_norm: r.vector(D)?,
            q: Matrix::read(r, D, D)?,
            k: Matrix::read(r, D, D)?,
            v: Matrix::read(r, D, D)?,
            time_out: Matrix::read(r, D, D)?,
            group_norm: r.vector(D)?,
            group_reduce: Matrix::read(r, D, GROUP_RANK)?,
            group_expand: Matrix::read(r, GROUP_RANK, D)?,
            ff_norm: r.vector(D)?,
            wi: Matrix::read(r, D, FF)?,
            wo: SparseMatrix::read(r, FF, D)?,
        })
    }

    fn run(
        &self,
        w: &[u8],
        state: &mut [f32],
        first_query: usize,
        key_mask: &[bool],
        rope: &[(f32, f32)],
        s: &mut Scratch,
    ) {
        let keys = state.len() / D;
        let start = first_query * D;
        let n = keys - first_query;
        let x = &mut s.norm[..keys * D];
        norm(state, &self.time_norm, x);
        s.quant.prepare(x, D);
        self.q.mul_prepared(w, &mut s.q, &s.quant, first_query);
        self.k.mul_prepared(w, &mut s.k, &s.quant, 0);
        self.v.mul_prepared(w, &mut s.v, &s.quant, 0);
        let queries = &mut s.q[..n * D];
        rotate(queries, &rope[first_query * (HEAD / 2)..]);
        rotate(&mut s.k[..keys * D], rope);
        let x = &mut x[start..];
        let state = &mut state[start..];
        attend(queries, &s.k, &s.v, keys, key_mask, x);
        let tmp = &mut s.temp[..n * D];
        self.time_out.mul(w, x, n, tmp, &mut s.quant);
        add(state, tmp);

        // A fully observed singleton group has one valid key at each time.
        // softmax([dot(q,k)]) = [1]. Approximate the fused O × V matrix
        // with its two rank-GROUP_RANK factors from offline SVD.
        norm(state, &self.group_norm, x);
        let reduced = &mut s.v[..n * GROUP_RANK];
        self.group_reduce.mul(w, x, n, reduced, &mut s.quant);
        self.group_expand.mul(w, reduced, n, tmp, &mut s.quant);
        add(state, tmp);

        norm(state, &self.ff_norm, x);
        let hidden = &mut s.hidden[..n * FF];
        self.wi.mul(w, x, n, hidden, &mut s.quant);
        relu(hidden);
        self.wo.mul(w, hidden, n, tmp, &mut s.quant);
        add(state, tmp);
    }
}

struct Scratch {
    hidden: Vec<f32>,
    temp: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    quant: Quantized,
}

impl Default for Scratch {
    fn default() -> Self {
        Self {
            hidden: vec![0.0; MAX_TOKENS * FF],
            temp: vec![0.0; MAX_TOKENS * D],
            norm: vec![0.0; MAX_TOKENS * D],
            q: vec![0.0; MAX_TOKENS * D],
            k: vec![0.0; MAX_TOKENS * D],
            v: vec![0.0; MAX_TOKENS * D],
            quant: Quantized::default(),
        }
    }
}

struct Model {
    input: Residual,
    reg: Vec<f32>,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    output: Residual,
    rope: Vec<(f32, f32)>,
}

impl Model {
    fn parse(w: &[u8]) -> Option<Self> {
        let mut r = Reader { bytes: w, pos: 0 };
        let magic = if cfg!(feature = "diagnostic-fp32") {
            b"C2FP32B1"
        } else if cfg!(feature = "full-group") {
            b"C2DUAL03"
        } else if cfg!(feature = "float-activations") {
            b"C2ACTF01"
        } else if cfg!(feature = "float-matrices") {
            b"C2HEADF1"
        } else if cfg!(feature = "benchmark") {
            b"C2BENCH1"
        } else {
            b"C2EDGE26"
        };
        if r.take(8)? != magic {
            return None;
        }
        let input = Residual::read(&mut r, PATCH * 3, D)?;
        let reg = r.vector(D)?;
        let layers = (0..12)
            .map(|_| Layer::read(&mut r))
            .collect::<Option<_>>()?;
        let final_norm = r.vector(D)?;
        let output = Residual::read(&mut r, D, Q * PATCH)?;
        let rope = (0..MAX_TOKENS)
            .flat_map(|pos| {
                (0..HEAD / 2).map(move |d| {
                    ((pos as f32) / 10000.0f32.powf(d as f32 / (HEAD / 2) as f32)).sin_cos()
                })
            })
            .collect();
        (r.pos == w.len()).then_some(Self {
            input,
            reg,
            layers,
            final_norm,
            output,
            rope,
        })
    }

    fn forecast(
        &self,
        w: &[u8],
        history: &[f32],
        horizon: usize,
        result: &mut [f64],
        s: &mut Scratch,
    ) {
        // A whole-call precision route at the model's public patch boundary.
        // Always reset it; no value-, task- or evaluation-phase dispatch.
        #[cfg(feature = "short-fp32")]
        {
            s.quant.exact = history.len() <= PATCH;
        }
        let c = history.len().div_ceil(PATCH);
        let f = horizon.div_ceil(PATCH);
        let n = c + 1 + f;
        let observed = history.iter().filter(|x| x.is_finite()).count();
        let loc = if observed > 0 {
            history
                .iter()
                .filter(|x| x.is_finite())
                .map(|&x| f64::from(x))
                .sum::<f64>()
                / observed as f64
        } else {
            0.0
        };
        let var = if observed > 0 {
            history
                .iter()
                .filter(|x| x.is_finite())
                .map(|&x| (f64::from(x) - loc).powi(2))
                .sum::<f64>()
                / observed as f64
        } else {
            1.0
        };
        // Upstream uses f32 variance and uses epsilon only if it rounds to
        // zero. Widen the accumulation when the f32 variance would overflow.
        let scale = match var as f32 {
            0.0 => 1e-5,
            x if x.is_infinite() => var.sqrt(),
            x => f64::from(x.sqrt()),
        };
        let padding = c * PATCH - history.len();
        let mut patches = [0.0; MAX_TOKENS * PATCH * 3];
        let mut key_mask = [true; MAX_TOKENS];
        key_mask[..c].fill(false);
        for p in 0..c {
            for j in 0..PATCH {
                let t = p * PATCH + j;
                let off = p * PATCH * 3 + j;
                patches[off] = (t as f32 - (c * PATCH) as f32) / 8192.0;
                if t >= padding && history[t - padding].is_finite() {
                    key_mask[p] = true;
                    patches[off + PATCH] =
                        (((f64::from(history[t - padding]) - loc) / scale) as f32).asinh();
                    patches[off + PATCH * 2] = 1.0;
                }
            }
        }
        for t in 0..f * PATCH {
            patches[((c + t / PATCH) * 3) * PATCH + t % PATCH] = t as f32 / 8192.0;
        }
        let mut state = vec![0.0; n * D];
        self.input
            .run(w, &patches, n - 1, &mut state[..(n - 1) * D], s);
        state.copy_within(c * D..(n - 1) * D, (c + 1) * D);
        state[c * D..(c + 1) * D].copy_from_slice(&self.reg);
        for (i, layer) in self.layers.iter().enumerate() {
            // The last block's context and REG states are read as time
            // attention keys/values, but the forecast head reads only
            // future states. All operations after time attention are local
            // to a token in the singleton-series contract.
            let first_query = if i + 1 == self.layers.len() { c + 1 } else { 0 };
            layer.run(w, &mut state, first_query, &key_mask[..n], &self.rope, s);
        }
        let mut future = [0.0; MAX_HORIZON / PATCH * D];
        norm(&state[(c + 1) * D..], &self.final_norm, &mut future);
        let mut out = [0.0; MAX_HORIZON * Q];
        self.output.run(w, &future, f, &mut out[..f * PATCH * Q], s);
        for t in 0..horizon {
            for q in 0..Q {
                let z = out[(t / PATCH * Q + q) * PATCH + t % PATCH];
                // Stock Chronos inverse normalization returns FP32. Retaining
                // extra precision here changes equality/crossing semantics,
                // especially for constant histories with the epsilon scale.
                result[t * Q + q] = if cfg!(feature = "benchmark") {
                    f64::from(z.sinh() * scale as f32 + loc as f32)
                } else {
                    f64::from(z.sinh()) * scale + loc
                };
            }
        }
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

fn relu(x: &mut [f32]) {
    for a in x {
        *a = a.max(0.0);
    }
}

fn norm(x: &[f32], weights: &[f32], y: &mut [f32]) {
    for (a, b) in x.chunks_exact(D).zip(y.chunks_exact_mut(D)) {
        let a: &[f32; D] = a.try_into().unwrap();
        let inv = (dot(a, a) / D as f32 + 1e-6).sqrt().recip();
        for ((out, z), w) in b.iter_mut().zip(a).zip(weights) {
            *out = (*z * inv) * w;
        }
    }
}

fn rotate(x: &mut [f32], rope: &[(f32, f32)]) {
    for (row, angles) in x.chunks_exact_mut(D).zip(rope.chunks_exact(HEAD / 2)) {
        for head in row.chunks_exact_mut(HEAD) {
            let (a, b) = head.split_at_mut(HEAD / 2);
            for ((x, y), (s, c)) in a.iter_mut().zip(b).zip(angles) {
                (*x, *y) = (*x * c - *y * s, *y * c + *x * s);
            }
        }
    }
}

fn attend(q: &[f32], k: &[f32], v: &[f32], n: usize, key_mask: &[bool], x: &mut [f32]) {
    let mut scores = [0.0f32; MAX_TOKENS];
    for (qr, out) in q.chunks_exact(D).zip(x.chunks_exact_mut(D)) {
        for (head, (query, result)) in qr
            .chunks_exact(HEAD)
            .zip(out.chunks_exact_mut(HEAD))
            .enumerate()
        {
            let offset = head * HEAD;
            let scores = &mut scores[..n];
            let mut max = f32::NEG_INFINITY;
            for ((b, other), &valid) in scores.iter_mut().zip(k.chunks_exact(D)).zip(key_mask) {
                if !valid {
                    *b = f32::NEG_INFINITY;
                    continue;
                }
                let key = &other[offset..offset + HEAD];
                // Unlike typical attention, the pinned model uses scale 1.
                *b = dot::<HEAD>(query.try_into().unwrap(), key.try_into().unwrap());
                max = max.max(*b);
            }
            let mut sum = 0.0;
            for b in scores.iter_mut() {
                *b = (*b - max).exp();
                sum += *b;
            }
            result.fill(0.0);
            let inv = sum.recip();
            for (p, other) in scores.iter().zip(v.chunks_exact(D)) {
                let prob = p * inv;
                for (a, b) in result.iter_mut().zip(&other[offset..offset + HEAD]) {
                    *a += prob * b;
                }
            }
        }
    }
}

/// Fixed-width float dot for attention and RMSNorm. The only supported row
/// widths are multiples of 16, so no SIMD load extends past either input.
#[inline(always)]
fn dot<const N: usize>(q: &[f32; N], k: &[f32; N]) -> f32 {
    const { assert!(N % 16 == 0) };
    let mut accum = [f32x4_splat(0.0); 4];
    for start in (0..N).step_by(16) {
        for (i, v) in accum.iter_mut().enumerate() {
            let off = start + i * 4;
            // SAFETY: every load covers four in-bounds floats in a 16-float
            // block of the fixed-width arrays; v128_load handles alignment.
            let (q, k) = unsafe {
                (
                    v128_load(q.as_ptr().add(off).cast()),
                    v128_load(k.as_ptr().add(off).cast()),
                )
            };
            *v = f32x4_add(*v, f32x4_mul(q, k));
        }
    }
    let sum = f32x4_add(f32x4_add(accum[0], accum[1]), f32x4_add(accum[2], accum[3]));
    (f32x4_extract_lane::<0>(sum) + f32x4_extract_lane::<1>(sum))
        + (f32x4_extract_lane::<2>(sum) + f32x4_extract_lane::<3>(sum))
}

struct State {
    weights: Vec<u8>,
    model: Option<Model>,
    scratch: Scratch,
    history: [f32; MAX_CONTEXT],
    result: [f64; MAX_HORIZON * Q],
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State {
        weights: Vec::new(), model: None, scratch: Scratch::default(),
        history: [0.0; MAX_CONTEXT], result: [0.0; MAX_HORIZON * Q],
    });
}

// The caller owns no pointers beyond the current instance. JS only accesses
// these buffers synchronously (except initial loading into a private instance).
#[unsafe(no_mangle)]
pub extern "C" fn reserve_weights(size: usize) -> *mut u8 {
    STATE.with_borrow_mut(|s| {
        if size == 0 || size > MAX_WEIGHTS || !s.weights.is_empty() {
            return std::ptr::null_mut();
        }
        s.weights = vec![0; size];
        s.weights.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn finish_weights() -> i32 {
    STATE.with_borrow_mut(|s| {
        if s.model.is_some() {
            return 0;
        }
        s.model = Model::parse(&s.weights);
        i32::from(s.model.is_some())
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
    if !(MIN_CONTEXT..=MAX_CONTEXT).contains(&context) || !(1..=MAX_HORIZON).contains(&horizon) {
        return 0;
    }
    STATE.with_borrow_mut(|s| {
        let Some(model) = &s.model else { return 0 };
        let input = &s.history[..context];
        if !input
            .iter()
            .all(|x| x.is_finite() || (cfg!(feature = "benchmark") && x.is_nan()))
        {
            return 0;
        }
        let result = &mut s.result[..horizon * Q];
        model.forecast(&s.weights, input, horizon, result, &mut s.scratch);
        i32::from(result.iter().all(|x| x.is_finite()))
    })
}
} // mod legacy

#[cfg(not(any(feature = "c2edge30", feature = "c3-mini", feature = "c3-small-front", feature = "c3-small-back", feature = "c3-small-1w", feature = "c3-small-agg")))]
mod matrix;
#[cfg(not(any(feature = "c2edge30", feature = "c3-mini", feature = "c3-small-front", feature = "c3-small-back", feature = "c3-small-1w", feature = "c3-small-agg")))]
pub use legacy::*;
