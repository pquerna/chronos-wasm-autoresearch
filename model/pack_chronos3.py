#!/usr/bin/env python3
"""Deterministic C3EDGE01 weight exporter for pinned Amazon Chronos-3 checkpoints.

Produces three compile-time-static artifacts (zero calibration data):
  - mini        (variant 1): Single all-in-one Worker (6L, D=512, FF=2048, 50.24 MB)
  - small-front (variant 2): 2-Worker pipeline shard A (L0..6 + front/text, 84.94 MB)
  - small-back  (variant 3): 2-Worker pipeline shard B (L7..11 + output + agg, 84.39 MB)
"""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / 'model/lock-chronos3.json').read_text())['models']


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def ensure_checkpoint(size: str) -> Path:
    entry = LOCK[size]
    dst_dir = ROOT / '.cache/model' / f'chronos-3-{size}'
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname, expected in entry['files'].items():
        local = dst_dir / fname
        if not local.exists():
            cached = Path(hf_hub_download(entry['repo'], fname, revision=entry['revision']))
            local.write_bytes(cached.read_bytes())
        actual = sha256_file(local)
        if actual != expected:
            raise RuntimeError(f'{size}/{fname}: sha256 mismatch {actual} != {expected}')
    return dst_dir


def write_f32(dst, arr):
    a = np.ascontiguousarray(arr, dtype='<f4')
    assert np.isfinite(a).all(), 'Non-finite FP32 parameter'
    dst.write(a.tobytes())


def write_f16(dst, arr):
    a = np.ascontiguousarray(arr, dtype='<f2')
    assert np.isfinite(a).all(), 'FP16 overflow'
    dst.write(a.tobytes())


def write_q8_g64(dst, arr, pad_cols: int | None = None, blk4: bool = False):
    w = np.ascontiguousarray(arr, dtype=np.float64)
    n, m = w.shape
    if pad_cols is not None:
        assert pad_cols >= m and pad_cols % 64 == 0
        if pad_cols > m:
            padded = np.zeros((n, pad_cols), dtype=np.float64)
            padded[:, :m] = w
            w = padded
            m = pad_cols
    assert m % 64 == 0, f'Q8_G64 requires width multiple of 64, got {m}'
    ng = m // 64
    wg = w.reshape(n, ng, 64)
    scale = np.max(np.abs(wg), axis=-1, keepdims=True) / 127.0
    safe = np.where(scale > 0, scale, 1.0)
    q = np.clip(np.rint(wg / safe), -127, 127)
    den = np.sum(q * q, axis=-1, keepdims=True)
    num = np.sum(wg * q, axis=-1, keepdims=True)
    scale = np.divide(num, den, out=scale.copy(), where=den > 0)
    scales_f16 = np.ascontiguousarray(scale.reshape(n, ng), dtype='<f2')
    assert np.isfinite(scales_f16).all(), 'Q8_G64 scale FP16 overflow'
    q_i8 = np.ascontiguousarray(q.astype(np.int8))
    if blk4:
        assert n % 4 == 0, f'Q8_BLK4 requires rows multiple of 4, got {n}'
        nb = n // 4
        # Per 4-row block: [ng x 4 f16 scales (ng*8 B)] followed by [ng x 4 x 64 i8 weights (ng*256 B)]
        s_blk = np.ascontiguousarray(scales_f16.reshape(nb, 4, ng).transpose(0, 2, 1)).view(np.uint8).reshape(nb, ng * 8)
        q_blk = np.ascontiguousarray(q_i8.reshape(nb, 4, ng, 64).transpose(0, 2, 1, 3)).view(np.uint8).reshape(nb, ng * 256)
        dst.write(np.ascontiguousarray(np.concatenate([s_blk, q_blk], axis=1)).tobytes())
    else:
        dst.write(scales_f16.tobytes())
        dst.write(q_i8.tobytes())


def write_q6_g64(dst, arr, pad_cols: int | None = None):
    w = np.ascontiguousarray(arr, dtype=np.float64)
    n, m = w.shape
    if pad_cols is not None:
        assert pad_cols >= m and pad_cols % 64 == 0
        if pad_cols > m:
            padded = np.zeros((n, pad_cols), dtype=np.float64)
            padded[:, :m] = w
            w = padded
            m = pad_cols
    assert m % 64 == 0, f'Q6_G64 requires width multiple of 64, got {m}'
    ng = m // 64
    wg = w.reshape(n, ng, 64)
    scale = np.max(np.abs(wg), axis=-1, keepdims=True) / 31.0
    for _ in range(3):
        safe = np.where(scale > 0, scale, 1.0)
        q = np.clip(np.rint(wg / safe), -31, 31)
        den = np.sum(q * q, axis=-1, keepdims=True)
        num = np.sum(wg * q, axis=-1, keepdims=True)
        scale = np.divide(num, den, out=scale.copy(), where=den > 0)
    scales_f16 = np.ascontiguousarray(scale.reshape(n, ng), dtype='<f2')
    assert np.isfinite(scales_f16).all(), 'Q6_G64 scale FP16 overflow'
    u = (q.astype(np.int16) + 32).astype(np.uint8)
    u0, u1, u2, u3 = u[:, :, 0:16], u[:, :, 16:32], u[:, :, 32:48], u[:, :, 48:64]
    lo01 = (u0 & 0x0F) | ((u1 & 0x0F) << 4)
    lo23 = (u2 & 0x0F) | ((u3 & 0x0F) << 4)
    low4 = np.ascontiguousarray(np.concatenate([lo01, lo23], axis=-1), dtype=np.uint8)
    high2 = np.ascontiguousarray(
        ((u0 >> 4) & 3) | (((u1 >> 4) & 3) << 2) | (((u2 >> 4) & 3) << 4) | (((u3 >> 4) & 3) << 6),
        dtype=np.uint8,
    )
    dst.write(scales_f16.tobytes())
    dst.write(low4.tobytes())
    dst.write(high2.tobytes())


FMT_Q8 = 1
FMT_Q6 = 2
FMT_Q4A = 3
FMT_FP16 = 4
FMT_Q12 = 5
FLAG_FWHT64 = 1


def _hadamard_64() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]])
    return h / 8.0


H64 = _hadamard_64()


def rotate_fwht64(arr: np.ndarray) -> np.ndarray:
    w = np.ascontiguousarray(arr, dtype=np.float64)
    n, m = w.shape
    assert m % 64 == 0
    return (w.reshape(n, m // 64, 64) @ H64).reshape(n, m)


def write_q4a_blk4(dst, arr):
    """4-row blocked affine least-squares asymmetric 4-bit (group 64, 144 B per 4x64 block)."""
    w = np.ascontiguousarray(arr, dtype=np.float64)
    n, m = w.shape
    assert n % 4 == 0 and m % 64 == 0, f'Q4a_BLK4 requires n%4==0, m%64==0, got {w.shape}'
    ng = m // 64
    wg = w.reshape(n, ng, 64)
    lo = np.min(wg, axis=-1, keepdims=True)
    hi = np.max(wg, axis=-1, keepdims=True)
    s = (hi - lo) / 15.0
    safe = np.where(s > 0, s, 1.0)
    q = np.clip(np.rint((wg - lo) / safe), 0, 15)
    for _ in range(3):
        qm = np.mean(q, axis=-1, keepdims=True)
        wm = np.mean(wg, axis=-1, keepdims=True)
        dq = q - qm
        den = np.sum(dq * dq, axis=-1, keepdims=True)
        num = np.sum(dq * (wg - wm), axis=-1, keepdims=True)
        s = np.divide(num, den, out=s.copy(), where=den > 0)
        lo = wm - s * qm
        safe = np.where(s > 0, s, 1.0)
        q = np.clip(np.rint((wg - lo) / safe), 0, 15)
    # Final least-squares refit of (s, lo) for the fixed integer q
    qm = np.mean(q, axis=-1, keepdims=True)
    wm = np.mean(wg, axis=-1, keepdims=True)
    dq = q - qm
    den = np.sum(dq * dq, axis=-1, keepdims=True)
    num = np.sum(dq * (wg - wm), axis=-1, keepdims=True)
    s = np.divide(num, den, out=s.copy(), where=den > 0)
    lo = wm - s * qm
    scales_f16 = np.ascontiguousarray(s.reshape(n, ng), dtype='<f2')
    zeros_f16 = np.ascontiguousarray(lo.reshape(n, ng), dtype='<f2')
    assert np.isfinite(scales_f16).all() and np.isfinite(zeros_f16).all(), 'Q4a_BLK4 f16 overflow'
    q_u8 = q.astype(np.uint8)
    # Pack 64 nibbles into 32 bytes: [0..16]=(q[0..16] | q[16..32]<<4), [16..32]=(q[32..48] | q[48..64]<<4)
    p0 = q_u8[:, :, 0:16] | (q_u8[:, :, 16:32] << 4)
    p1 = q_u8[:, :, 32:48] | (q_u8[:, :, 48:64] << 4)
    packed = np.concatenate([p0, p1], axis=-1)  # [n, ng, 32]
    nb = n // 4
    s_blk = np.ascontiguousarray(scales_f16.reshape(nb, 4, ng).transpose(0, 2, 1)).view(np.uint8).reshape(nb, ng * 8)
    z_blk = np.ascontiguousarray(zeros_f16.reshape(nb, 4, ng).transpose(0, 2, 1)).view(np.uint8).reshape(nb, ng * 8)
    q_blk = np.ascontiguousarray(packed.reshape(nb, 4, ng, 32).transpose(0, 2, 1, 3)).reshape(nb, ng * 128)
    dst.write(np.ascontiguousarray(np.concatenate([s_blk, z_blk, q_blk], axis=1)).tobytes())


def write_q12_g64(dst, arr):
    """Symmetric 12-bit (group 64, 98 B per group): [n*ng f16 scales | n*ng*64 low bytes | n*ng*32 high nibbles]."""
    w = np.ascontiguousarray(arr, dtype=np.float64)
    n, m = w.shape
    assert m % 64 == 0, f'Q12_G64 requires m%64==0, got {w.shape}'
    ng = m // 64
    wg = w.reshape(n, ng, 64)
    s = np.max(np.abs(wg), axis=-1, keepdims=True) / 2047.0
    for _ in range(2):
        safe = np.where(s > 0, s, 1.0)
        q = np.clip(np.rint(wg / safe), -2047, 2047)
        den = np.sum(q * q, axis=-1, keepdims=True)
        num = np.sum(wg * q, axis=-1, keepdims=True)
        s = np.divide(num, den, out=s.copy(), where=den > 0)
    scales_f16 = np.ascontiguousarray(s.reshape(n, ng), dtype='<f2')
    assert np.isfinite(scales_f16).all(), 'Q12_G64 f16 overflow'
    u = (q.astype(np.int32) + 2048).astype(np.uint16)  # [1..4095]
    lo8 = np.ascontiguousarray((u & 0xFF).astype(np.uint8))  # [n, ng, 64]
    hi4 = (u >> 8).astype(np.uint8)  # [n, ng, 64] in 0..15
    h0 = hi4[:, :, 0:16] | (hi4[:, :, 16:32] << 4)
    h1 = hi4[:, :, 32:48] | (hi4[:, :, 48:64] << 4)
    hi_packed = np.ascontiguousarray(np.concatenate([h0, h1], axis=-1), dtype=np.uint8)  # [n, ng, 32]
    dst.write(scales_f16.tobytes())
    dst.write(lo8.tobytes())
    dst.write(hi_packed.tobytes())


def write_tagged_mat(dst, arr, fmt: int, fwht64: bool = False):
    if fwht64 and fmt in (FMT_Q8, FMT_Q6, FMT_Q4A):
        arr = rotate_fwht64(arr)
    dst.write(np.asarray([fmt], dtype='<u4').tobytes())
    if fmt == FMT_Q8:
        write_q8_g64(dst, arr, blk4=False)
    elif fmt == FMT_Q6:
        write_q6_g64(dst, arr)
    elif fmt == FMT_Q4A:
        write_q4a_blk4(dst, arr)
    elif fmt == FMT_FP16:
        write_f16(dst, arr)
    elif fmt == FMT_Q12:
        write_q12_g64(dst, arr)
    else:
        raise ValueError(f'Unknown format tag: {fmt}')


def get_small_1w_recipe(name: str) -> dict:
    """Data-free mixed-precision recipes for single-Worker c3-small-1w (< 96 MB peak RAM)."""
    # Default v1_mixed: keep high-kurtosis / <20 dB SQNR tensors at Q8/Q6, OUT_OUT+OUT_RES at Q12, rest Q4a_BLK4.
    if name == 'v1_mixed':
        return {
            'in_out': FMT_Q8,
            'frame_out': FMT_Q4A,
            'text': FMT_Q4A,
            'out_hid': FMT_Q6,
            'out_out': FMT_Q12,
            'out_res': FMT_Q12,
            'layer_fn': lambda idx, role: (
                FMT_Q8 if (idx == 0 and role in ('time_q', 'time_k', 'time_v')) else
                FMT_Q6 if (idx in (0, 11) and role == 'ff_wo') else
                FMT_Q4A
            ),
        }
    if name == 'v2_out_fp16':
        return {
            'in_out': FMT_Q8,
            'frame_out': FMT_Q4A,
            'text': FMT_Q4A,
            'out_hid': FMT_Q4A,
            'out_out': FMT_FP16,
            'out_res': FMT_Q12,
            'layer_fn': lambda idx, role: (
                FMT_Q8 if (idx == 0 and role in ('time_q', 'time_k', 'time_v')) else
                FMT_Q4A
            ),
        }
    if name == 'v3_q4a_all':
        return {
            'in_out': FMT_Q8,
            'frame_out': FMT_Q4A,
            'text': FMT_Q4A,
            'out_hid': FMT_Q4A,
            'out_out': FMT_Q12,
            'out_res': FMT_Q12,
            'layer_fn': lambda idx, role: FMT_Q4A,
        }
    if name == 'v4_wo_q6':
        # Upgrade ALL low-SQNR wo projections (L0, L1, L2, L11) + L0 time QKV + out_hid; in_out at Q6 (34.3 dB)
        return {
            'in_out': FMT_Q6,
            'frame_out': FMT_Q4A,
            'text': FMT_Q4A,
            'out_hid': FMT_Q6,
            'out_out': FMT_Q12,
            'out_res': FMT_Q12,
            'layer_fn': lambda idx, role: (
                FMT_Q8 if (idx == 0 and role in ('time_q', 'time_k', 'time_v')) else
                FMT_Q6 if (role == 'ff_wo' and idx in (0, 1, 2, 11)) else
                FMT_Q4A
            ),
        }
    if name == 'v5_l0_full_q6':
        # Upgrade ALL of Layer 0 + L11.wo + out_hid to Q6 (L0 time QKV Q8), in_out Q6
        return {
            'fwht64': False,
            'in_out': FMT_Q6,
            'frame_out': FMT_Q4A,
            'text': FMT_Q4A,
            'out_hid': FMT_Q6,
            'out_out': FMT_Q12,
            'out_res': FMT_Q12,
            'layer_fn': lambda idx, role: (
                FMT_Q8 if (idx == 0 and role in ('time_q', 'time_k', 'time_v')) else
                FMT_Q6 if (idx == 0 or (idx == 11 and role == 'ff_wo')) else
                FMT_Q4A
            ),
        }
    if name == 'v6_fwht_wo_q6':
        # Data-free FWHT-64 orthogonal rotation + v4_wo_q6 mixed precision (+0.25 to +6.4 dB SQNR for 0 extra bytes!)
        return {
            'fwht64': True,
            'in_out': FMT_Q6,
            'frame_out': FMT_Q4A,
            'text': FMT_Q4A,
            'out_hid': FMT_Q6,
            'out_out': FMT_Q12,
            'out_res': FMT_Q12,
            'layer_fn': lambda idx, role: (
                FMT_Q6 if (idx == 0 and role in ('time_q', 'time_k', 'time_v')) else
                FMT_Q6 if (role == 'ff_wo' and idx in (0, 1, 2, 3, 11)) else
                FMT_Q4A
            ),
        }
    if name == 'v7_fwht_q4a_all':
        # Data-free FWHT-64 + pure Q4a on all 12 layers + Q12 OUT_OUT/OUT_RES (82.3 MB weights -> ~91.6 MB RAM!)
        return {
            'fwht64': True,
            'in_out': FMT_Q6,
            'frame_out': FMT_Q4A,
            'text': FMT_Q4A,
            'out_hid': FMT_Q6,
            'out_out': FMT_Q12,
            'out_res': FMT_Q12,
            'layer_fn': lambda idx, role: FMT_Q4A,
        }
    raise ValueError(f'Unknown small-1w recipe: {name}')


def write_small_1w(dst, t, recipe_name: str):
    r = get_small_1w_recipe(recipe_name)
    fwht = bool(r.get('fwht64', False))
    lfn = r['layer_fn']
    # Front
    write_f16(dst, t.get_tensor('input_patch_embedding.hidden_layer.weight'))
    write_f32(dst, t.get_tensor('input_patch_embedding.hidden_layer.bias'))
    write_tagged_mat(dst, t.get_tensor('input_patch_embedding.output_layer.weight'), r['in_out'], fwht)
    write_f32(dst, t.get_tensor('input_patch_embedding.output_layer.bias'))
    write_f16(dst, t.get_tensor('input_patch_embedding.residual_layer.weight'))
    write_f32(dst, t.get_tensor('input_patch_embedding.residual_layer.bias'))
    write_f16(dst, t.get_tensor('frame.mlp.hidden_layer.weight'))
    write_f32(dst, t.get_tensor('frame.mlp.hidden_layer.bias'))
    write_tagged_mat(dst, t.get_tensor('frame.mlp.output_layer.weight'), r['frame_out'], fwht)
    write_f32(dst, t.get_tensor('frame.mlp.output_layer.bias'))
    write_f16(dst, t.get_tensor('frame.mlp.residual_layer.weight'))
    write_f32(dst, t.get_tensor('frame.mlp.residual_layer.bias'))
    write_f32(dst, t.get_tensor('text.sentinel.weight').reshape(-1))
    write_f32(dst, t.get_tensor('text.tags.weight'))
    write_tagged_mat(dst, t.get_tensor('text.projector.hidden_layer.weight'), r['text'], fwht)
    write_f32(dst, t.get_tensor('text.projector.hidden_layer.bias'))
    write_tagged_mat(dst, t.get_tensor('text.projector.output_layer.weight'), r['text'], fwht)
    write_f32(dst, t.get_tensor('text.projector.output_layer.bias'))
    write_tagged_mat(dst, t.get_tensor('text.projector.residual_layer.weight'), r['text'], fwht)
    write_f32(dst, t.get_tensor('text.projector.residual_layer.bias'))
    write_f32(dst, t.get_tensor('shared.weight')[1])
    # 12 Encoder Layers
    for idx in range(12):
        block = f'encoder.block.{idx}.layer'
        write_f32(dst, t.get_tensor(f'{block}.0.layer_norm.weight'))
        write_tagged_mat(dst, t.get_tensor(f'{block}.0.self_attention.q.weight'), lfn(idx, 'time_q'), fwht)
        write_tagged_mat(dst, t.get_tensor(f'{block}.0.self_attention.k.weight'), lfn(idx, 'time_k'), fwht)
        write_tagged_mat(dst, t.get_tensor(f'{block}.0.self_attention.v.weight'), lfn(idx, 'time_v'), fwht)
        write_tagged_mat(dst, t.get_tensor(f'{block}.0.self_attention.o.weight'), lfn(idx, 'time_o'), fwht)
        write_f32(dst, t.get_tensor(f'{block}.0.self_attention.q_norm.weight'))
        write_f32(dst, t.get_tensor(f'{block}.0.self_attention.k_norm.weight'))
        write_f32(dst, t.get_tensor(f'{block}.0.self_attention.logn_gain'))
        write_f32(dst, t.get_tensor(f'{block}.1.layer_norm.weight'))
        write_tagged_mat(dst, t.get_tensor(f'{block}.1.self_attention.q.weight'), lfn(idx, 'grp_q'), fwht)
        write_tagged_mat(dst, t.get_tensor(f'{block}.1.self_attention.k.weight'), lfn(idx, 'grp_k'), fwht)
        write_tagged_mat(dst, t.get_tensor(f'{block}.1.self_attention.v.weight'), lfn(idx, 'grp_v'), fwht)
        write_tagged_mat(dst, t.get_tensor(f'{block}.1.self_attention.o.weight'), lfn(idx, 'grp_o'), fwht)
        write_f32(dst, t.get_tensor(f'{block}.1.self_attention.q_norm.weight'))
        write_f32(dst, t.get_tensor(f'{block}.1.self_attention.k_norm.weight'))
        write_f32(dst, t.get_tensor(f'{block}.1.self_attention.logn_gain'))
        write_f32(dst, t.get_tensor(f'{block}.1.series_rope.signal'))
        write_f32(dst, t.get_tensor(f'{block}.2.layer_norm.weight'))
        wi = t.get_tensor(f'{block}.2.mlp.wi.weight')
        wo = t.get_tensor(f'{block}.2.mlp.wo.weight')
        order = np.argsort(np.max(np.abs(wo), axis=0))
        write_tagged_mat(dst, wi[order, :], lfn(idx, 'ff_wi'), fwht)
        write_tagged_mat(dst, wo[:, order], lfn(idx, 'ff_wo'), fwht)
    # Back (core forecasting head, no aggregation head)
    write_f32(dst, t.get_tensor('encoder.final_layer_norm.weight'))
    write_tagged_mat(dst, t.get_tensor('output_patch_embedding.hidden_layer.weight'), r['out_hid'], fwht)
    write_f32(dst, t.get_tensor('output_patch_embedding.hidden_layer.bias'))
    write_tagged_mat(dst, t.get_tensor('output_patch_embedding.output_layer.weight'), r['out_out'], False)
    write_f32(dst, t.get_tensor('output_patch_embedding.output_layer.bias'))
    write_tagged_mat(dst, t.get_tensor('output_patch_embedding.residual_layer.weight'), r['out_res'], False)
    write_f32(dst, t.get_tensor('output_patch_embedding.residual_layer.bias'))


def write_front(dst, t, io_inner_q8: bool = False, blk4: bool = False):
    w_q8 = lambda d, a: write_q8_g64(d, a, blk4=blk4)
    w_inner = w_q8 if io_inner_q8 else write_f16
    # input_patch_embedding (inner output_layer optional Q8_G64; outer layers FP16)
    write_f16(dst, t.get_tensor('input_patch_embedding.hidden_layer.weight'))
    write_f32(dst, t.get_tensor('input_patch_embedding.hidden_layer.bias'))
    w_inner(dst, t.get_tensor('input_patch_embedding.output_layer.weight'))
    write_f32(dst, t.get_tensor('input_patch_embedding.output_layer.bias'))
    write_f16(dst, t.get_tensor('input_patch_embedding.residual_layer.weight'))
    write_f32(dst, t.get_tensor('input_patch_embedding.residual_layer.bias'))
    # frame.mlp (inner output_layer optional Q8_G64; outer layers FP16)
    write_f16(dst, t.get_tensor('frame.mlp.hidden_layer.weight'))
    write_f32(dst, t.get_tensor('frame.mlp.hidden_layer.bias'))
    w_inner(dst, t.get_tensor('frame.mlp.output_layer.weight'))
    write_f32(dst, t.get_tensor('frame.mlp.output_layer.bias'))
    write_f16(dst, t.get_tensor('frame.mlp.residual_layer.weight'))
    write_f32(dst, t.get_tensor('frame.mlp.residual_layer.bias'))
    # text prefix (sentinel FP32, tags FP32, projector Q8_G64 + FP32 biases)
    write_f32(dst, t.get_tensor('text.sentinel.weight').reshape(-1))
    write_f32(dst, t.get_tensor('text.tags.weight'))
    w_q8(dst, t.get_tensor('text.projector.hidden_layer.weight'))
    write_f32(dst, t.get_tensor('text.projector.hidden_layer.bias'))
    w_q8(dst, t.get_tensor('text.projector.output_layer.weight'))
    write_f32(dst, t.get_tensor('text.projector.output_layer.bias'))
    w_q8(dst, t.get_tensor('text.projector.residual_layer.weight'))
    write_f32(dst, t.get_tensor('text.projector.residual_layer.bias'))
    # [REG] token = shared.weight[1]
    write_f32(dst, t.get_tensor('shared.weight')[1])


def write_encoder_layer(dst, t, idx: int, blk4: bool = False):
    w_q8 = lambda d, a: write_q8_g64(d, a, blk4=blk4)
    block = f'encoder.block.{idx}.layer'
    # Time self-attention (Q8_G64 weights, FP32 norms & logn_gain; [K,V,Q] when blk4)
    write_f32(dst, t.get_tensor(f'{block}.0.layer_norm.weight'))
    if blk4:
        w_q8(dst, t.get_tensor(f'{block}.0.self_attention.k.weight'))
        w_q8(dst, t.get_tensor(f'{block}.0.self_attention.v.weight'))
        w_q8(dst, t.get_tensor(f'{block}.0.self_attention.q.weight'))
    else:
        w_q8(dst, t.get_tensor(f'{block}.0.self_attention.q.weight'))
        w_q8(dst, t.get_tensor(f'{block}.0.self_attention.k.weight'))
        w_q8(dst, t.get_tensor(f'{block}.0.self_attention.v.weight'))
    w_q8(dst, t.get_tensor(f'{block}.0.self_attention.o.weight'))
    write_f32(dst, t.get_tensor(f'{block}.0.self_attention.q_norm.weight'))
    write_f32(dst, t.get_tensor(f'{block}.0.self_attention.k_norm.weight'))
    write_f32(dst, t.get_tensor(f'{block}.0.self_attention.logn_gain'))
    # Group self-attention (full multi-row Q8_G64 + SeriesPhase FP32; [K,V,Q] when blk4)
    write_f32(dst, t.get_tensor(f'{block}.1.layer_norm.weight'))
    if blk4:
        w_q8(dst, t.get_tensor(f'{block}.1.self_attention.k.weight'))
        w_q8(dst, t.get_tensor(f'{block}.1.self_attention.v.weight'))
        w_q8(dst, t.get_tensor(f'{block}.1.self_attention.q.weight'))
    else:
        w_q8(dst, t.get_tensor(f'{block}.1.self_attention.q.weight'))
        w_q8(dst, t.get_tensor(f'{block}.1.self_attention.k.weight'))
        w_q8(dst, t.get_tensor(f'{block}.1.self_attention.v.weight'))
    w_q8(dst, t.get_tensor(f'{block}.1.self_attention.o.weight'))
    write_f32(dst, t.get_tensor(f'{block}.1.self_attention.q_norm.weight'))
    write_f32(dst, t.get_tensor(f'{block}.1.self_attention.k_norm.weight'))
    write_f32(dst, t.get_tensor(f'{block}.1.self_attention.logn_gain'))
    write_f32(dst, t.get_tensor(f'{block}.1.series_rope.signal'))
    # FeedForward (exact wo-col-max neuron-sorted SiLU FFN in Q8_G64)
    write_f32(dst, t.get_tensor(f'{block}.2.layer_norm.weight'))
    wi = t.get_tensor(f'{block}.2.mlp.wi.weight')
    wo = t.get_tensor(f'{block}.2.mlp.wo.weight')
    order = np.argsort(np.max(np.abs(wo), axis=0))
    w_q8(dst, wi[order, :])
    w_q8(dst, wo[:, order])


def write_agg_head(dst, t, d_model: int, agg_q6: bool, blk4: bool = False):
    qfn = write_q6_g64 if agg_q6 else (lambda d, a, pad_cols=None: write_q8_g64(d, a, pad_cols=pad_cols, blk4=blk4))
    pad_tok = d_model + 64  # D + 17 padded up to multiple of 64
    qfn(dst, t.get_tensor('aggregation_head.token_block.hidden_layer.weight'), pad_cols=pad_tok)
    write_f32(dst, t.get_tensor('aggregation_head.token_block.hidden_layer.bias'))
    qfn(dst, t.get_tensor('aggregation_head.token_block.output_layer.weight'))
    write_f32(dst, t.get_tensor('aggregation_head.token_block.output_layer.bias'))
    qfn(dst, t.get_tensor('aggregation_head.token_block.residual_layer.weight'), pad_cols=pad_tok)
    write_f32(dst, t.get_tensor('aggregation_head.token_block.residual_layer.bias'))
    for q_i in range(3):
        write_f32(dst, t.get_tensor(f'aggregation_head.queries.{q_i}'))
    for pair in range(2):
        ai = pair * 2
        fi = pair * 2 + 1
        write_f32(dst, t.get_tensor(f'aggregation_head.layers.{ai}.layer_norm.weight'))
        qfn(dst, t.get_tensor(f'aggregation_head.layers.{ai}.self_attention.q.weight'))
        qfn(dst, t.get_tensor(f'aggregation_head.layers.{ai}.self_attention.k.weight'))
        qfn(dst, t.get_tensor(f'aggregation_head.layers.{ai}.self_attention.v.weight'))
        qfn(dst, t.get_tensor(f'aggregation_head.layers.{ai}.self_attention.o.weight'))
        write_f32(dst, t.get_tensor(f'aggregation_head.layers.{ai}.self_attention.q_norm.weight'))
        write_f32(dst, t.get_tensor(f'aggregation_head.layers.{ai}.self_attention.k_norm.weight'))
        write_f32(dst, t.get_tensor(f'aggregation_head.layers.{fi}.layer_norm.weight'))
        wi = t.get_tensor(f'aggregation_head.layers.{fi}.mlp.wi.weight')
        wo = t.get_tensor(f'aggregation_head.layers.{fi}.mlp.wo.weight')
        order = np.argsort(np.max(np.abs(wo), axis=0))
        qfn(dst, wi[order, :])
        qfn(dst, wo[:, order])
    write_f32(dst, t.get_tensor('aggregation_head.final_layer_norm.weight'))
    qfn(dst, t.get_tensor('aggregation_head.output_block.hidden_layer.weight'))
    write_f32(dst, t.get_tensor('aggregation_head.output_block.hidden_layer.bias'))
    write_f16(dst, t.get_tensor('aggregation_head.output_block.output_layer.weight'))
    write_f32(dst, t.get_tensor('aggregation_head.output_block.output_layer.bias'))
    write_f16(dst, t.get_tensor('aggregation_head.output_block.residual_layer.weight'))
    write_f32(dst, t.get_tensor('aggregation_head.output_block.residual_layer.bias'))


def write_back(dst, t, d_model: int, agg_q6: bool, io_inner_q8: bool = False, blk4: bool = False):
    w_inner = (lambda d, a: write_q8_g64(d, a, blk4=blk4)) if io_inner_q8 else write_f16
    # encoder.final_layer_norm
    write_f32(dst, t.get_tensor('encoder.final_layer_norm.weight'))
    # output_patch_embedding (output & residual always lossless native FP16)
    w_inner(dst, t.get_tensor('output_patch_embedding.hidden_layer.weight'))
    write_f32(dst, t.get_tensor('output_patch_embedding.hidden_layer.bias'))
    write_f16(dst, t.get_tensor('output_patch_embedding.output_layer.weight'))
    write_f32(dst, t.get_tensor('output_patch_embedding.output_layer.bias'))
    write_f16(dst, t.get_tensor('output_patch_embedding.residual_layer.weight'))
    write_f32(dst, t.get_tensor('output_patch_embedding.residual_layer.bias'))
    # aggregation_head
    write_agg_head(dst, t, d_model, agg_q6=agg_q6)


VARIANTS = {
    'mini':        {'size': 'mini',  'id': 1, 'd_model': 512, 'layers': range(0, 6),  'front': True,  'back': True,  'agg_q6': True,  'io_inner_q8': True,  'meta_file': 'artifact-c3-mini.json'},
    'small-front': {'size': 'small', 'id': 2, 'd_model': 768, 'layers': range(0, 7),  'front': True,  'back': False, 'agg_q6': False, 'io_inner_q8': False, 'meta_file': 'artifact-c3-small-front.json'},
    'small-back':  {'size': 'small', 'id': 3, 'd_model': 768, 'layers': range(7, 12), 'front': False, 'back': True,  'agg_q6': True,  'io_inner_q8': False, 'meta_file': 'artifact-c3-small-back.json'},
    'small-1w':    {'size': 'small', 'id': 4, 'd_model': 768, 'layers': range(0, 12), 'front': True,  'back': True,  'agg_q6': False, 'io_inner_q8': True,  'meta_file': 'artifact-c3-small-1w.json'},
}


def pack_variant(name: str):
    v = VARIANTS[name]
    ckpt_dir = ensure_checkpoint(v['size'])
    out_dir = ROOT / '.cache/artifacts/chronos-3'
    out_dir.mkdir(parents=True, exist_ok=True)
    recipe_name = os.environ.get('C3_SMALL_1W_RECIPE', 'v6_fwht_wo_q6')
    core_size = None
    core_sha = None
    agg_offset = None
    agg_size = None
    agg_sha = None
    with tempfile.NamedTemporaryFile(dir=out_dir, prefix=f'.{name}-', delete=False) as dst:
        tmp = Path(dst.name)
        try:
            with safe_open(ckpt_dir / 'model.safetensors', framework='numpy') as t:
                dst.write(b'C3EDGE01')
                hdr_flags = FLAG_FWHT64 if (v['id'] == 4 and get_small_1w_recipe(recipe_name).get('fwht64', False)) else 0
                dst.write(np.asarray([v['id'], hdr_flags], dtype='<u4').tobytes())
                if v['id'] == 4:
                    write_small_1w(dst, t, recipe_name)
                    dst.flush()
                    core_size = dst.tell()
                    # Append self-contained C3EDGE01 VARIANT_ID=5 (Q8 aggregation head) in the same R2 object
                    # so c3-small-1w and c3-small-agg load their own slices via R2 range requests.
                    agg_offset = core_size
                    dst.write(b'C3EDGE01')
                    dst.write(np.asarray([5, 0], dtype='<u4').tobytes())
                    write_agg_head(dst, t, v['d_model'], agg_q6=False, blk4=True)
                    dst.flush()
                    agg_size = dst.tell() - agg_offset
                else:
                    blk4 = v['id'] == 1
                    if v['front']:
                        write_front(dst, t, io_inner_q8=v['io_inner_q8'], blk4=blk4)
                    for layer_idx in v['layers']:
                        write_encoder_layer(dst, t, layer_idx, blk4=blk4)
                    if v['back']:
                        write_back(dst, t, v['d_model'], agg_q6=v['agg_q6'], io_inner_q8=v['io_inner_q8'], blk4=blk4)
            dst.close()
            digest = sha256_file(tmp)
            if v['id'] == 4:
                with tmp.open('rb') as f:
                    h_core = hashlib.sha256()
                    rem = core_size
                    while rem > 0:
                        chunk = f.read(min(1 << 20, rem))
                        h_core.update(chunk)
                        rem -= len(chunk)
                    core_sha = h_core.hexdigest()
                    h_agg = hashlib.sha256()
                    rem = agg_size
                    while rem > 0:
                        chunk = f.read(min(1 << 20, rem))
                        h_agg.update(chunk)
                        rem -= len(chunk)
                    agg_sha = h_agg.hexdigest()
            final = out_dir / f'{digest}.bin'
            os.replace(tmp, final)
        finally:
            if tmp.exists():
                tmp.unlink()
    total_size = final.stat().st_size
    meta = {
        'key': f'chronos-3/{digest}.bin',
        'sha256': core_sha if core_sha is not None else digest,
        'size': core_size if core_size is not None else total_size,
        'variant': name,
        'variantId': v['id'],
        'model': LOCK[v['size']]['repo'],
        'checkpoint': LOCK[v['size']]['revision'],
        'format': 'C3EDGE01',
        'dModel': v['d_model'],
        'layers': [v['layers'].start, v['layers'].stop],
        'hasFront': v['front'],
        'hasBack': v['back'],
        'aggQ6': v['agg_q6'],
        'ioInnerQ8': v['io_inner_q8'],
    }
    if v['id'] == 4:
        meta['rangeOffset'] = 0
        meta['totalSize'] = total_size
        meta['totalSha256'] = digest
        meta['aggVariantId'] = 5
        meta['aggOffset'] = agg_offset
        meta['aggSize'] = agg_size
        meta['aggSha256'] = agg_sha
    gen = ROOT / 'worker/generated'
    gen.mkdir(parents=True, exist_ok=True)
    (gen / v['meta_file']).write_text(json.dumps(meta, indent=2) + '\n')
    if v['id'] == 4:
        print(
            f'{name:<12}: core={core_size:>11,} B ({core_size/1e6:5.2f} MB) + '
            f'agg={agg_size:>10,} B ({agg_size/1e6:5.2f} MB) = {total_size:>11,} B ({total_size/1e6:5.2f} MB) | '
            f'key={digest[:16]}... -> worker/generated/{v["meta_file"]}'
        )
    else:
        print(f'{name:<12}: {meta["size"]:>11,} B ({meta["size"]/1e6:5.2f} MB) | sha256={digest[:16]}... -> worker/generated/{v["meta_file"]}')
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variants', nargs='*', choices=list(VARIANTS.keys()))
    args = parser.parse_args()
    for name in (args.variants or list(VARIANTS.keys())):
        pack_variant(name)


if __name__ == '__main__':
    main()
