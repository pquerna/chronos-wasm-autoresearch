#!/usr/bin/env python3
"""RFC 0005 Milestone 2: >=3 alternating paired CPU/latency benchmark + fresh promotion panel.

1. Paired CPU/latency benchmark: 5 alternating paired runs (Python FP32 vs workerd C2EDGE30)
   across short (512/64), extended_horizon (512/1024), and long (8192/1024) on one pinned CPU.
2. Fresh promotion panel: 24 newly generated, never-seen multi-regime time series (with ground
   truth holdout horizons) evaluated once against 120M PyTorch FP32 for SQL, WQL, MASE,
   80% coverage, asinh/floored fidelity, crossings, and memory.
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from campaigns.rfc5 import evaluate as r5

official = r5.official
QUANTILES = np.array([0.1 * q for q in range(1, 10)], dtype=np.float64)


def pinball(y_true, q_pred):
    # y_true: (h,), q_pred: (h, 9)
    diff = y_true[:, None] - q_pred
    loss = np.maximum(QUANTILES[None, :] * diff, (QUANTILES[None, :] - 1.0) * diff)
    return float(2.0 * loss.mean())


def score_forecast(history, truth, pred):
    obs = np.array([x for x in history if x is not None and math.isfinite(x)], dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    q = np.asarray(pred, dtype=np.float64)
    abs_scale = float(np.mean(np.abs(np.diff(obs)))) if len(obs) > 1 else 1.0
    if abs_scale == 0.0:
        abs_scale = float(np.std(obs)) or 1.0
    y_abs = float(np.mean(np.abs(y))) or 1.0
    pb = pinball(y, q)
    mae = float(np.mean(np.abs(y - q[:, 4])))
    cov80 = float(np.mean((y >= q[:, 0]) & (y <= q[:, -1])))
    return {
        'SQL': pb / abs_scale,
        'WQL': pb / y_abs,
        'MASE': mae / abs_scale,
        'coverage80': cov80,
    }


def build_fresh_promotion_panel():
    """24 fresh, never-seen synthetic/OOD time series with ground-truth horizons (seed 20261204)."""
    rng = np.random.default_rng(20261204)
    cases = []

    def add(name, arr, horizon, miss_frac=0.0):
        arr = np.asarray(arr, dtype=np.float64)
        hist = arr[:-horizon]
        truth = arr[-horizon:]
        if miss_frac > 0:
            mask = rng.random(len(hist)) < miss_frac
            mask[-1] = False
            history = [None if m else float(v) for m, v in zip(mask, hist)]
        else:
            history = [float(v) for v in hist]
        cases.append({'name': name, 'history': history, 'truth': [float(v) for v in truth], 'horizon': horizon})

    # Short & medium regimes (512 context, 24-96 horizon)
    t = np.arange(576)
    add('trend_multi_harmonic_512_64', 100 + 0.35 * t + 12 * np.sin(2 * np.pi * t / 24) + 5 * np.cos(2 * np.pi * t / 168) + rng.normal(0, 1.5, len(t)), 64)
    add('regime_step_shift_512_64', np.where(t < 320, 10 + np.sin(t / 10), 45 + 2.5 * np.sin(t / 10)) + rng.normal(0, 0.8, len(t)), 64)
    add('exponential_growth_512_48', 5.0 * np.exp(0.004 * np.arange(560)) + rng.normal(0, 0.3, 560), 48)
    add('damped_oscillation_512_64', 50 + 30 * np.exp(-t / 250) * np.sin(t / 8) + rng.normal(0, 0.4, len(t)), 64)
    add('ar1_high_persist_512_64', np.cumsum(rng.normal(0.02, 0.5, 576)), 64)
    add('heavy_tail_t3_512_64', 20 * np.sin(t / 19) + rng.standard_t(3, len(t)), 64)
    add('intermittent_poisson_512_64', (rng.random(576) < 0.15) * rng.poisson(4, 576), 64)
    add('sparse_bursty_512_96', (rng.random(608) < 0.08) * rng.gamma(2.0, 5.0, 608), 96)
    add('missing_30pct_seasonal_512_64', 10 + 4 * np.sin(2 * np.pi * t / 30) + rng.normal(0, 0.4, len(t)), 64, miss_frac=0.30)
    add('outlier_spikes_512_64', 5 * np.sin(t / 12) + (rng.random(len(t)) < 0.02) * rng.normal(0, 35, len(t)) + rng.normal(0, 0.3, len(t)), 64)
    add('negative_scale_512_64', -1e4 - 500 * np.sin(t / 17) - 3 * t + rng.normal(0, 20, len(t)), 64)
    add('micro_scale_512_64', 1e-5 * (np.sin(t / 11) + 0.5 * np.cos(t / 31) + rng.normal(0, 0.05, len(t))), 64)
    add('piecewise_linear_512_64', np.piecewise(t.astype(float), [t < 200, (t >= 200) & (t < 400), t >= 400], [lambda x: 0.2 * x, lambda x: 40 - 0.1 * (x - 200), lambda x: 20 + 0.3 * (x - 400)]) + rng.normal(0, 0.5, len(t)), 64)
    add('short_history_36_12', 100 + 2 * np.arange(48) + 8 * np.sin(np.arange(48) / 3) + rng.normal(0, 0.8, 48), 12)
    add('very_short_history_9_4', [10.0, 11.5, 13.0, 12.2, 14.0, 15.8, 16.5, 17.9, 19.0, 20.1, 21.4, 22.8, 24.0], 4)
    add('near_flat_drift_256_32', 42.0 + 1e-3 * np.arange(288) + rng.normal(0, 2e-4, 288), 32)
    add('square_wave_512_64', np.where((t // 24) % 2 == 0, 10.0, 0.0) + rng.normal(0, 0.1, len(t)), 64)
    add('chirp_freq_sweep_512_64', 10 * np.sin(0.0008 * t * t) + rng.normal(0, 0.2, len(t)), 64)

    # Extended horizon (512 context, 512-1024 horizon)
    t_ext = np.arange(512 + 512)
    add('extended_seasonal_512_512', 50 + 15 * np.sin(2 * np.pi * t_ext / 48) + 6 * np.cos(2 * np.pi * t_ext / 192) + rng.normal(0, 1.0, len(t_ext)), 512)
    t_ext2 = np.arange(512 + 1024)
    add('extended_trend_512_1024', 10 + 0.05 * t_ext2 + 8 * np.sin(2 * np.pi * t_ext2 / 96) + rng.normal(0, 0.7, len(t_ext2)), 1024)

    # Long context (4096-8192 context, 96-1024 horizon)
    t_l1 = np.arange(4096 + 96)
    add('long_daily_weekly_4096_96', 200 + 0.01 * t_l1 + 30 * np.sin(2 * np.pi * t_l1 / 24) + 20 * np.cos(2 * np.pi * t_l1 / 168) + 10 * np.sin(2 * np.pi * t_l1 / 720) + rng.normal(0, 3.0, len(t_l1)), 96)
    t_l2 = np.arange(8192 + 96)
    add('long_regime_8192_96', np.where(t_l2 < 5000, 100 + 20 * np.sin(2 * np.pi * t_l2 / 96), 140 + 35 * np.sin(2 * np.pi * t_l2 / 96)) + rng.normal(0, 2.5, len(t_l2)), 96)
    add('long_missing_8192_128', 50 + 12 * np.sin(2 * np.pi * np.arange(8192 + 128) / 64) + rng.normal(0, 1.2, 8192 + 128), 128, miss_frac=0.20)
    t_l4 = np.arange(8192 + 1024)
    add('long_max_envelope_8192_1024', 300 + 40 * np.sin(2 * np.pi * t_l4 / 256) + 15 * np.cos(2 * np.pi * t_l4 / 1024) + rng.normal(0, 4.0, len(t_l4)), 1024)
    return cases


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cpu', type=int, default=12)
    p.add_argument('--runs', type=int, default=5)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    py = official.Python(args.cpu, args.output / 'python.log')
    wa = r5.WasmC2Edge30(args.cpu, args.output / 'workerd.log')
    try:
        # Warmup both backends
        probe = {'history': [math.sin(i / 7.0) for i in range(64)], 'horizon': 16}
        py.forecast(probe)
        wa.forecast(probe)

        # 1. >=3 alternating paired CPU/latency benchmark across all 3 RFC 0005 profiles
        profiles = [
            ('short', 512, 64),
            ('extended_horizon', 512, 1024),
            ('long', 8192, 1024),
        ]
        paired = {}
        for pname, ctx, hor in profiles:
            hist = [float(math.sin(i / 13.0) + 0.2 * math.cos(i / 7.0)) for i in range(ctx)]
            case = {'history': hist, 'horizon': hor}
            py_cpu, wa_cpu, py_wall, wa_wall = [], [], [], []
            for run_idx in range(args.runs):
                if run_idx % 2 == 0:
                    rp = py.forecast(case)
                    rw = wa.forecast(case)
                else:
                    rw = wa.forecast(case)
                    rp = py.forecast(case)
                py_cpu.append(rp['cpu_ms'])
                wa_cpu.append(rw['cpu_ms'])
                py_wall.append(rp['wall_ms'])
                wa_wall.append(rw['wall_ms'])
            paired[pname] = {
                'context': ctx,
                'horizon': hor,
                'runs': args.runs,
                'python_cpu_ms': py_cpu,
                'wasm_cpu_ms': wa_cpu,
                'python_cpu_p50_ms': statistics.median(py_cpu),
                'wasm_cpu_p50_ms': statistics.median(wa_cpu),
                'python_wall_p50_ms': statistics.median(py_wall),
                'wasm_wall_p50_ms': statistics.median(wa_wall),
                'wasm_vs_python_cpu_ratio_p50': statistics.median(wa_cpu) / statistics.median(py_cpu),
                'wasm_linear_bytes': wa.max_linear_bytes,
            }
            print(f"PAIRED {pname:16s} ({ctx:4d}/{hor:4d}): py_p50={paired[pname]['python_cpu_p50_ms']:7.1f}ms  wa_p50={paired[pname]['wasm_cpu_p50_ms']:7.1f}ms  ratio={paired[pname]['wasm_vs_python_cpu_ratio_p50']:.3f}x", flush=True)

        # 2. Fresh 24-case out-of-sample promotion panel
        promo_cases = build_fresh_promotion_panel()
        promo_rows = []
        for idx, c in enumerate(promo_cases):
            req = {'history': c['history'], 'horizon': c['horizon']}
            if idx % 2 == 0:
                rp = py.forecast(req)
                rw = wa.forecast(req)
            else:
                rw = wa.forecast(req)
                rp = py.forecast(req)
            fid = r5.fidelity(req, rp['values'], rw['values'])
            sp = score_forecast(c['history'], c['truth'], rp['values'])
            sw = score_forecast(c['history'], c['truth'], rw['values'])
            promo_rows.append({
                'name': c['name'],
                'context': len(c['history']),
                'horizon': c['horizon'],
                'python_scores': sp,
                'wasm_scores': sw,
                'fidelity': fid,
                'python_cpu_ms': rp['cpu_ms'],
                'wasm_cpu_ms': rw['cpu_ms'],
            })
            print(f"PROMO  {c['name']:30s} asinh_x={fid['asinh_max']:.4f} flr_x={fid['floored_max']:.4f} SQL={(sw['SQL']/sp['SQL']-1)*100:+5.2f}% MASE={(sw['MASE']/sp['MASE']-1)*100:+5.2f}%", flush=True)

        # Summarize promotion panel
        failures = []
        if wa.max_linear_bytes > r5.WASM_SAFE_CAP_BYTES:
            failures.append(f'linear bytes {wa.max_linear_bytes} > {r5.WASM_SAFE_CAP_BYTES}')
        promo_metrics = {}
        for m in ('SQL', 'WQL', 'MASE'):
            deltas = [r5.difference(r['python_scores'][m], r['wasm_scores'][m]) for r in promo_rows]
            geo = math.expm1(statistics.mean(math.log1p(d) for d in deltas))
            worst = max(deltas)
            promo_metrics[m] = {'geomean_pct': geo * 100, 'worst_case_pct': worst * 100}
            if geo > 0.015:
                failures.append(f'promo {m} geo {geo*100:+.3f}% > 1.5%')
            if worst > 0.05:
                failures.append(f'promo {m} worst {worst*100:+.2f}% > 5%')
        for r in promo_rows:
            f = r['fidelity']
            if f['asinh_mean'] > 0.05 or f['asinh_max'] > 0.25:
                failures.append(f"promo {r['name']} asinh: mean={f['asinh_mean']:.4f}, max={f['asinh_max']:.4f}")
            if f['floored_mean'] > 0.20 or f['floored_max'] > 1.0:
                failures.append(f"promo {r['name']} floored: mean={f['floored_mean']:.4f}, max={f['floored_max']:.4f}")
            for k in ('positions', 'pairs'):
                if f['wasm'][k] - f['python'][k] > 0.01:
                    failures.append(f"promo {r['name']} crossing {k} > +1pp")
        exc_pos = statistics.mean(r['fidelity']['wasm']['positions'] - r['fidelity']['python']['positions'] for r in promo_rows)
        exc_pair = statistics.mean(r['fidelity']['wasm']['pairs'] - r['fidelity']['python']['pairs'] for r in promo_rows)
        exc_sev = statistics.mean(r['fidelity']['wasm']['severity'] - r['fidelity']['python']['severity'] for r in promo_rows)
        py_cov = statistics.mean(r['python_scores']['coverage80'] for r in promo_rows)
        wa_cov = statistics.mean(r['wasm_scores']['coverage80'] for r in promo_rows)
        add_cov_pp = (abs(wa_cov - 0.8) - abs(py_cov - 0.8)) * 100
        if exc_pos > 0.0025:
            failures.append(f'promo excess positions {exc_pos:.6f} > 0.0025')
        if exc_pair > 0.0025:
            failures.append(f'promo excess pairs {exc_pair:.6f} > 0.0025')
        if exc_sev > r5.SEVERITY_ROUNDOFF_FLOOR:
            failures.append(f'promo excess severity {exc_sev:.3e} > 1e-6')
        if add_cov_pp > 2.0:
            failures.append(f'promo add cov {add_cov_pp:+.2f} pp > 2 pp')

        out = {
            'paired_cpu_benchmark': paired,
            'promotion_panel': {
                'passed': len(failures) == 0,
                'failures': failures,
                'cases_count': len(promo_rows),
                'max_wasm_linear_bytes': wa.max_linear_bytes,
                'metrics': promo_metrics,
                'excess_positions': exc_pos,
                'excess_pairs': exc_pair,
                'excess_severity': exc_sev,
                'add_coverage_err_pp': add_cov_pp,
                'worst_asinh_max': max(r['fidelity']['asinh_max'] for r in promo_rows),
                'worst_floored_max': max(r['fidelity']['floored_max'] for r in promo_rows),
                'python_cpu_ms_total': sum(r['python_cpu_ms'] for r in promo_rows),
                'wasm_cpu_ms_total': sum(r['wasm_cpu_ms'] for r in promo_rows),
                'wasm_vs_python_cpu_ratio': sum(r['wasm_cpu_ms'] for r in promo_rows) / sum(r['python_cpu_ms'] for r in promo_rows),
                'cases': promo_rows,
            },
        }
        official.write_json(args.output / 'report.json', out)
        print('\nPROMOTION SUMMARY:', json.dumps({k: v for k, v in out['promotion_panel'].items() if k != 'cases'}, indent=2), flush=True)
    finally:
        py.close()
        wa.close()


if __name__ == '__main__':
    main()
