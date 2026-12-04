#!/usr/bin/env python3
"""Deterministic C2EDGE26 exporter for the pinned checkpoint; no calibration data."""
import argparse
import json
import heapq
import os
import tempfile

# Bound offline projection fusion to one BLAS thread (no effect on WASM).
if __name__ == '__main__':
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
from safetensors import safe_open

from fetch import LOCK, MODEL, ROOT, sha256, verify

# Development-only whole-module precision ablation, never input/data routed.
DEVELOPMENT_ABLATION = 'input_fp32'


def cosine_pairs(wi, rms_gain):
    """Match FF rows using checkpoint weights only; never remove a row."""
    directions = wi * rms_gain
    norm = np.linalg.norm(directions, axis=1, keepdims=True)
    directions /= np.where(norm > 0, norm, 1)
    similarity = directions @ directions.T
    np.fill_diagonal(similarity, -np.inf)
    # First serve rows with a strong neighbor, then greedily take the best
    # remaining partner. Stable order and argmax give deterministic ties.
    order = np.argsort(-similarity.max(axis=1), kind='stable')
    available = np.ones(wi.shape[0], dtype=bool)
    assert len(available) % 2 == 0
    pairs = []
    for a in order:
        if not available[a]:
            continue
        available[a] = False
        partners = np.flatnonzero(available)
        b = partners[np.argmax(similarity[a, partners])]
        available[b] = False
        pairs.extend((a, b))
    return pairs


def exact_word_dictionary(dst, x):
    """Lossless canonical Huffman high words, row offsets and raw low words."""
    words = np.ascontiguousarray(x, dtype='<f4').view('<u4').reshape(-1)
    dictionary, indices, counts = np.unique((words >> 16).astype('<u2'), return_inverse=True, return_counts=True)
    size = len(dictionary)
    heap = [(int(n), i, i) for i, n in enumerate(counts)]
    heapq.heapify(heap)
    nodes = [None] * size
    serial = size
    while len(heap) > 1:
        a, _, left = heapq.heappop(heap); b, _, right = heapq.heappop(heap)
        node = len(nodes); nodes.append((left, right))
        heapq.heappush(heap, (a+b, serial, node)); serial += 1
    lengths = np.zeros(size, dtype=np.uint8)
    stack = [(heap[0][2], 0)]
    while stack:
        node, depth = stack.pop()
        if node < size: lengths[node] = depth
        else:
            a, b = nodes[node]; stack.extend(((a,depth+1),(b,depth+1)))
    maximum = int(lengths.max())
    assert maximum <= 32, 'Unsupported canonical code length'
    reverse_codes = np.zeros(size, dtype=np.uint64)
    code = previous = 0
    for i in sorted(range(size), key=lambda j:(int(lengths[j]),j)):
        length = int(lengths[i]); code <<= length-previous
        reverse_codes[i] = int(f'{code:0{length}b}'[::-1],2) if length else 0
        code += 1; previous = length
    rows, width = x.shape
    code_lengths = lengths[indices].reshape(rows,width).astype(np.uint64)
    row_bytes = (code_lengths.sum(axis=1)+7)//8
    offsets = np.concatenate(([0], np.cumsum(row_bytes))).astype('<u4')
    total = int(offsets[-1]); packed = np.zeros(total+8,dtype=np.uint8)
    if maximum:
        within = np.cumsum(code_lengths,axis=1)-code_lengths
        positions = within+offsets[:-1,None].astype(np.uint64)*8
        byte_indices = (positions.reshape(-1)//8).astype(np.intp)
        shifted = reverse_codes[indices] << (positions.reshape(-1)%8)
        for b in range((maximum+14)//8):
            np.bitwise_or.at(packed,byte_indices+b,((shifted>>(8*b))&255).astype(np.uint8))
    start = dst.tell()
    dst.write(bytes([maximum,0,0,0]))
    dst.write(np.asarray([size],dtype='<u4').tobytes())
    dst.write(dictionary.astype('<u2').tobytes()); dst.write(lengths.tobytes())
    dst.write(offsets.tobytes()); dst.write(packed[:total].tobytes())
    dst.write((words&65535).astype('<u2').tobytes())
    flat_bits = (size-1).bit_length()
    flat_size = 8+2*size+(words.size*flat_bits+7)//8+words.size*2
    return words.size*4, dst.tell()-start, flat_size


def pack(dst, t, ff_bits, ff_pairing, benchmark=False, diagnostic_fp32=False, full_group=False, head_fp32=False, float_activations=False):
    # Combined development ablation: compare full-group with the established
    # FP32-weight output head, preserving quantized head activation values.
    head_fp32 = head_fp32 or full_group
    exact_sizes = {'fallbackRawBytes': 0, 'fallbackPackedBytes': 0, 'fallbackFlatDictionaryBytes': 0}

    def tensor(name):
        return t.get_tensor(name)

    def vector(name, rows=None):
        x = tensor(name)
        dst.write(np.ascontiguousarray(x if rows is None else x[rows], dtype='<f4').tobytes())

    def encode_matrix(x, bits, sparse=False, exact=None):
        n, m = x.shape
        if diagnostic_fp32 or bits == 32:
            # Whole-model storage-precision ablation versus the FP32
            # diagnostic. Arithmetic and biases remain FP32, no calibration.
            storage_bits = 16 if diagnostic_fp32 else 32
            dst.write(bytes([storage_bits, 0, 0, 0]))
            width = (m + 31) // 32 * 32
            padded = np.zeros((n, width), dtype='<f2' if storage_bits == 16 else '<f4')
            padded[:, :m] = x
            assert np.isfinite(padded).all(), 'FP16 storage overflow'
            dst.write(padded.tobytes())
            return
        dst.write(bytes([bits, 0, 0, 0]))
        width = (m + 31) // 32 * 32
        limit = (1 << (bits - 1)) - 1
        scale = np.max(np.abs(x), axis=1, keepdims=True) / limit
        safe_scale = np.where(scale > 0, scale, 1)
        q = np.zeros((n, width), dtype=np.int8)
        q[:, :m] = np.clip(np.rint(x / safe_scale), -limit, limit).astype(np.int8)
        if full_group and bits == 8:
            # Closed-form optimum for these fixed integer codes. No code
            # updates, calibration observations or scale-factor sweeps.
            codes = q[:, :m].astype(np.float64)
            denominator = np.sum(codes*codes, axis=1, keepdims=True)
            numerator = np.sum(x.astype(np.float64)*codes, axis=1, keepdims=True)
            optimal = np.divide(numerator, denominator, out=scale.astype(np.float64), where=denominator > 0)
            scale = optimal.astype(np.float32)
        if bits == 4:
            lanes = (q + 8).astype(np.uint8).reshape(n, -1, 32)
            q = (lanes[:, :, :16] | (lanes[:, :, 16:] << 4)).reshape(n, -1)
        dst.write(scale.astype('<f4').tobytes())
        if sparse:
            assert bits == 8 and n % 32 == 0 and m == width
            # Interleave each input pair once, before hot SIMD dot products.
            q = q.reshape(n // 32, 32, width // 2, 2).transpose(0, 2, 1, 3)
        dst.write(q.tobytes())
        if full_group and bits == 8:
            original = x if exact is None else exact
            raw = np.zeros((n, width), dtype='<f4')
            raw[:, :m] = original
            raw_size, packed_size, flat_size = exact_word_dictionary(dst, raw)
            exact_sizes['fallbackRawBytes'] += raw_size
            exact_sizes['fallbackPackedBytes'] += packed_size
            exact_sizes['fallbackFlatDictionaryBytes'] += flat_size

    def matrix(name, bits=8, rows=None):
        if full_group and DEVELOPMENT_ABLATION == 'attention_fp32' and '.0.self_attention.' in name:
            bits = 32
        x = tensor(name)
        encode_matrix(x if rows is None else x[rows], bits)

    def embedding(prefix, rows=None):
        for layer in ('hidden_layer', 'output_layer', 'residual_layer'):
            select = None if layer == 'hidden_layer' else rows
            matrix(f'{prefix}.{layer}.weight', rows=select, bits=32 if (head_fp32 and prefix == 'output_patch_embedding') or (full_group and DEVELOPMENT_ABLATION == 'input_fp32' and prefix == 'input_patch_embedding') else 8)
            vector(f'{prefix}.{layer}.bias', rows=select)

    magic = b'C2FP32B1' if diagnostic_fp32 else b'C2DUAL03' if full_group else b'C2HEADF1' if head_fp32 else b'C2ACTF01' if float_activations else b'C2BENCH1' if benchmark else b'C2EDGE26'
    dst.write(magic)
    embedding('input_patch_embedding')
    vector('shared.weight', 1)
    for i in range(12):
        block = f'encoder.block.{i}.layer'
        vector(f'{block}.0.layer_norm.weight')
        for p in 'qkvo':
            matrix(f'{block}.0.self_attention.{p}.weight')
        vector(f'{block}.1.layer_norm.weight')
        group_attn = f'{block}.1.self_attention'
        o = tensor(f'{group_attn}.o.weight').astype(np.float64)
        v = tensor(f'{group_attn}.v.weight').astype(np.float64)
        if diagnostic_fp32 or full_group:
            # Original unfused singleton V then O: no low-rank approximation.
            group_bits = 32 if full_group and DEVELOPMENT_ABLATION == 'group_fp32' else 8
            encode_matrix(v.astype(np.float32), group_bits)
            encode_matrix(o.astype(np.float32), group_bits)
        else:
            u, singular, vt = np.linalg.svd(o @ v, full_matrices=False)
            rank = 192
            balanced = np.sqrt(singular[:rank])
            encode_matrix((balanced[:, None] * vt[:rank]).astype(np.float32), 8)
            encode_matrix((u[:, :rank] * balanced[None, :]).astype(np.float32), 8)
        rms_name = f'{block}.2.layer_norm.weight'
        vector(rms_name)
        wi = tensor(f'{block}.2.mlp.wi.weight')
        wo = tensor(f'{block}.2.mlp.wo.weight')
        exact_wi, exact_wo = wi, wo
        if ff_pairing == 'cosine' and not diagnostic_fp32:
            pairs = cosine_pairs(wi, tensor(rms_name))
            # Apply the same permutation on either side of ReLU. All
            # quantized products and per-row scales are retained.
            wi, wo = wi[pairs], wo[:, pairs]
        ff_fp32 = full_group and DEVELOPMENT_ABLATION == 'ff_fp32'
        encode_matrix(wi, 32 if ff_fp32 else ff_bits, exact=exact_wi)
        encode_matrix(wo, 32 if ff_fp32 else 8, sparse=True, exact=exact_wo)
    vector('encoder.final_layer_norm.weight')
    indices = range(2, 19, 2) if benchmark else (2, 10, 18)
    rows = [16 * q + t for q in indices for t in range(16)]
    embedding('output_patch_embedding', rows)
    if full_group:
        assert 0 < exact_sizes['fallbackPackedBytes'] < exact_sizes['fallbackFlatDictionaryBytes'] < exact_sizes['fallbackRawBytes'], 'Canonical sideplane encoding did not reduce storage'
    return exact_sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ff-bits', type=int, choices=[4, 8], default=8)
    parser.add_argument('--ff-pairing', choices=['cosine', 'adjacent'], default='cosine')
    parser.add_argument('--benchmark', action='store_true', help='nine native decile outputs; separate benchmark artifact')
    parser.add_argument('--diagnostic-fp32', action='store_true', help='local storage ablation: original full-rank V/O, IEEE FP16 weights and FP32 arithmetic')
    parser.add_argument('--full-group', action='store_true', help='original full-rank V/O with otherwise unchanged INT8 matrices')
    parser.add_argument('--head-fp32', action='store_true', help='FP32 output embedding, rank192 INT8 encoder')
    parser.add_argument('--float-activations', action='store_true', help='unchanged INT8 weights, FP32 activation arithmetic')
    args = parser.parse_args()
    if args.full_group and args.ff_bits != 8:
        parser.error('dual-precision benchmark format requires eight-bit main encoder weights')
    if (args.diagnostic_fp32 or args.full_group or args.head_fp32 or args.float_activations) and not args.benchmark:
        parser.error('diagnostic ablations require --benchmark; production format is unchanged')
    if sum((args.diagnostic_fp32,args.full_group,args.head_fp32,args.float_activations)) > 1:
        parser.error('one-factor ablations are mutually exclusive')
    verify()
    out = ROOT / '.cache/artifacts/chronos-2'
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out, prefix='.artifact-', delete=False) as dst:
        tmp = dst.name
        try:
            with safe_open(MODEL / 'model.safetensors', framework='numpy') as t:
                layout = pack(dst, t, args.ff_bits, args.ff_pairing, args.benchmark, args.diagnostic_fp32, args.full_group, args.head_fp32, args.float_activations)
            dst.close()
            digest = sha256(out / tmp)
            name = f'{digest}.bin'
            file = out / name
            os.replace(tmp, file)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    metadata = {'key': f'chronos-2/{name}', 'sha256': digest, 'size': file.stat().st_size,
                'checkpoint': LOCK['revision'], 'format': 'C2FP32B1' if args.diagnostic_fp32 else 'C2DUAL03' if args.full_group else 'C2HEADF1' if args.head_fp32 else 'C2ACTF01' if args.float_activations else 'C2BENCH1' if args.benchmark else 'C2EDGE26', 'ffBits': 16 if args.diagnostic_fp32 else args.ff_bits,
                'ffPairing': 'original' if args.diagnostic_fp32 else args.ff_pairing,
                'groupRank': 768 if args.diagnostic_fp32 or args.full_group else 192,
                'developmentAblation': DEVELOPMENT_ABLATION if args.full_group else None,
                'encoderScalePolicy': 'closed-form least-squares for fixed original INT8 codes' if args.full_group else 'max-absolute',
                'shortContextPrecision': 'original FP32 for all history lengths1..16; native FP32 activations; original FF order' if args.full_group else None,
                'fallbackStorage': 'lossless canonical Huffman high words + raw low words; bounded row decode; diagnostic only' if args.full_group else None,
                'outputWeightBits': 16 if args.diagnostic_fp32 else 32 if args.full_group or args.head_fp32 else 8}
    metadata.update(layout)
    generated = ROOT / 'worker/generated'
    generated.mkdir(parents=True, exist_ok=True)
    (generated / 'artifact.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata))


if __name__ == '__main__':
    main()
