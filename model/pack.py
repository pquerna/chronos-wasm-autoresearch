#!/usr/bin/env python3
"""Deterministic C2EDGE26 exporter for the pinned checkpoint; no calibration data."""
import argparse
import json
import os
import tempfile

# Bound offline projection fusion to one BLAS thread (no effect on WASM).
if __name__ == '__main__':
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
from safetensors import safe_open

from fetch import LOCK, MODEL, ROOT, sha256, verify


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


def pack(dst, t, ff_bits, ff_pairing, benchmark=False):
    def tensor(name):
        return t.get_tensor(name)

    def vector(name, rows=None):
        x = tensor(name)
        dst.write(np.ascontiguousarray(x if rows is None else x[rows], dtype='<f4').tobytes())

    def encode_matrix(x, bits, sparse=False):
        n, m = x.shape
        dst.write(bytes([bits, 0, 0, 0]))
        width = (m + 31) // 32 * 32
        limit = (1 << (bits - 1)) - 1
        scale = np.max(np.abs(x), axis=1, keepdims=True) / limit
        safe_scale = np.where(scale > 0, scale, 1)
        q = np.zeros((n, width), dtype=np.int8)
        q[:, :m] = np.clip(np.rint(x / safe_scale), -limit, limit).astype(np.int8)
        if bits == 4:
            lanes = (q + 8).astype(np.uint8).reshape(n, -1, 32)
            q = (lanes[:, :, :16] | (lanes[:, :, 16:] << 4)).reshape(n, -1)
        dst.write(scale.astype('<f4').tobytes())
        if sparse:
            assert bits == 8 and n % 32 == 0 and m == width
            # Interleave each input pair once, before hot SIMD dot products.
            q = q.reshape(n // 32, 32, width // 2, 2).transpose(0, 2, 1, 3)
        dst.write(q.tobytes())

    def matrix(name, bits=8, rows=None):
        x = tensor(name)
        encode_matrix(x if rows is None else x[rows], bits)

    def embedding(prefix, rows=None):
        for layer in ('hidden_layer', 'output_layer', 'residual_layer'):
            select = None if layer == 'hidden_layer' else rows
            matrix(f'{prefix}.{layer}.weight', rows=select)
            vector(f'{prefix}.{layer}.bias', rows=select)

    dst.write(b'C2BENCH1' if benchmark else b'C2EDGE26')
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
        u, singular, vt = np.linalg.svd(o @ v, full_matrices=False)
        rank = 192
        balanced = np.sqrt(singular[:rank])
        encode_matrix((balanced[:, None] * vt[:rank]).astype(np.float32), 8)
        encode_matrix((u[:, :rank] * balanced[None, :]).astype(np.float32), 8)
        rms_name = f'{block}.2.layer_norm.weight'
        vector(rms_name)
        wi = tensor(f'{block}.2.mlp.wi.weight')
        wo = tensor(f'{block}.2.mlp.wo.weight')
        if ff_pairing == 'cosine':
            pairs = cosine_pairs(wi, tensor(rms_name))
            # Apply the same permutation on either side of ReLU. All
            # quantized products and per-row scales are retained.
            wi, wo = wi[pairs], wo[:, pairs]
        encode_matrix(wi, ff_bits)
        encode_matrix(wo, 8, sparse=True)
    vector('encoder.final_layer_norm.weight')
    indices = range(2, 19, 2) if benchmark else (2, 10, 18)
    rows = [16 * q + t for q in indices for t in range(16)]
    embedding('output_patch_embedding', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ff-bits', type=int, choices=[4, 8], default=8)
    parser.add_argument('--ff-pairing', choices=['cosine', 'adjacent'], default='cosine')
    parser.add_argument('--benchmark', action='store_true', help='nine native decile outputs; separate benchmark artifact')
    args = parser.parse_args()
    verify()
    out = ROOT / '.cache/artifacts/chronos-2'
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out, prefix='.artifact-', delete=False) as dst:
        tmp = dst.name
        try:
            with safe_open(MODEL / 'model.safetensors', framework='numpy') as t:
                pack(dst, t, args.ff_bits, args.ff_pairing, args.benchmark)
            dst.close()
            digest = sha256(out / tmp)
            name = f'{digest}.bin'
            file = out / name
            os.replace(tmp, file)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    metadata = {'key': f'chronos-2/{name}', 'sha256': digest, 'size': file.stat().st_size,
                'checkpoint': LOCK['revision'], 'format': 'C2BENCH1' if args.benchmark else 'C2EDGE26', 'ffBits': args.ff_bits,
                'ffPairing': args.ff_pairing}
    generated = ROOT / 'worker/generated'
    generated.mkdir(parents=True, exist_ok=True)
    (generated / 'artifact.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata))


if __name__ == '__main__':
    main()
