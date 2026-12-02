#!/usr/bin/env python3
"""Deterministic C2EDGE05 exporter for the pinned checkpoint; no calibration data."""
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


def pack(dst, t, ff_bits):
    group = 3072

    def tensor(name):
        return t.get_tensor(name)

    def vector(name, rows=None):
        x = tensor(name)
        dst.write(np.ascontiguousarray(x if rows is None else x[rows], dtype='<f4').tobytes())

    def encode_matrix(x, bits):
        n, m = x.shape
        dst.write(bytes([bits, 0, 0, 0]))
        # Interleave scale and weights inside each row and group. Only the
        # final group of the 48-wide input matrices requires padding.
        records = []
        for k in range(0, m, group):
            tile = x[:, k:k + group]
            width = (tile.shape[1] + 31) // 32 * 32
            limit = (1 << (bits - 1)) - 1
            scale = np.max(np.abs(tile), axis=1, keepdims=True) / limit
            safe_scale = np.where(scale > 0, scale, 1)
            q = np.zeros((n, width), dtype=np.int8)
            q[:, :tile.shape[1]] = np.clip(np.rint(tile / safe_scale), -limit, limit).astype(np.int8)
            if bits == 4:
                lanes = (q + 8).astype(np.uint8).reshape(n, -1, 32)
                q = (lanes[:, :, :16] | (lanes[:, :, 16:] << 4)).reshape(n, -1)
            records.extend((scale.astype('<f4').view(np.uint8), q.view(np.uint8)))
        dst.write(np.concatenate(records, axis=1).tobytes())

    def matrix(name, bits=8, rows=None):
        x = tensor(name)
        encode_matrix(x if rows is None else x[rows], bits)

    def embedding(prefix, rows=None):
        for layer in ('hidden_layer', 'output_layer', 'residual_layer'):
            select = None if layer == 'hidden_layer' else rows
            matrix(f'{prefix}.{layer}.weight', rows=select)
            vector(f'{prefix}.{layer}.bias', rows=select)

    dst.write(b'C2EDGE05')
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
        vector(f'{block}.2.layer_norm.weight')
        for p in ('wi', 'wo'):
            matrix(f'{block}.2.mlp.{p}.weight', ff_bits)
    vector('encoder.final_layer_norm.weight')
    rows = [16 * q + t for q in (2, 10, 18) for t in range(16)]
    embedding('output_patch_embedding', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ff-bits', type=int, choices=[4, 8], default=8)
    args = parser.parse_args()
    verify()
    out = ROOT / '.cache/artifacts/chronos-2'
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out, prefix='.artifact-', delete=False) as dst:
        tmp = dst.name
        try:
            with safe_open(MODEL / 'model.safetensors', framework='numpy') as t:
                pack(dst, t, args.ff_bits)
            dst.close()
            digest = sha256(out / tmp)
            name = f'{digest}.bin'
            file = out / name
            os.replace(tmp, file)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    metadata = {'key': f'chronos-2/{name}', 'sha256': digest, 'size': file.stat().st_size,
                'checkpoint': LOCK['revision'], 'format': 'C2EDGE05', 'ffBits': args.ff_bits}
    generated = ROOT / 'worker/generated'
    generated.mkdir(parents=True, exist_ok=True)
    (generated / 'artifact.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata))


if __name__ == '__main__':
    main()
