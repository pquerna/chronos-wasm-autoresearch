#!/usr/bin/env python3
"""RFC 0005 prospective development evaluator for C2EDGE30 in local workerd.

Preserves RFC 0002's frozen 43-task + 8-synthetic panel and official fev scoring,
applying RFC 0005's prospective asinh + scale-floored fidelity gates, calibrated
1e-6 crossing-severity floor, and empirical 96 MB WASM_SAFE_CAP memory gate.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import math
import statistics
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / '.cache/c2edge30/build'
spec = importlib.util.spec_from_file_location('official_campaign', ROOT / 'campaigns/official/run.py')
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)
from fev.task import EvaluationWindow

WASM_SAFE_CAP_BYTES = 96_000_000
SEVERITY_ROUNDOFF_FLOOR = 1e-6


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def difference(a, b):
    if a is None or b is None or not math.isfinite(a) or not math.isfinite(b):
        return None
    if a == 0:
        return 0.0 if b == 0 else math.inf
    return b / a - 1


def fidelity(case, a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape == (case['horizon'], 9)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    observed = np.array([x for x in case['history'] if x is not None], dtype=np.float64)
    assert len(observed)
    loc = float(observed.mean())
    scale = float(observed.std()) or 1e-5
    # Legacy unfloored diagnostic
    e_legacy = np.abs(a - b) / scale
    # RFC 0005 prospective fidelity: normalized asinh space + scale-floored output space
    za = np.arcsinh((a - loc) / scale)
    zb = np.arcsinh((b - loc) / scale)
    dz = np.abs(za - zb)
    denom = np.maximum(scale, 0.05 * np.abs(a - loc))
    e_floored = np.abs(a - b) / denom
    result = {
        'asinh_mean': float(dz.mean()),
        'asinh_max': float(dz.max()),
        'floored_mean': float(e_floored.mean()),
        'floored_max': float(e_floored.max()),
        'legacy_mean': float(e_legacy.mean()),
        'legacy_max': float(e_legacy.max()),
    }
    for name, arr in [('python', a), ('wasm', b)]:
        inversions = np.maximum(-np.diff(arr, axis=1), 0)
        result[name] = {
            'positions': float(np.any(inversions > 0, axis=1).mean()),
            'pairs': float((inversions > 0).mean()),
            'severity': float(inversions.sum(axis=1).mean() / scale),
            'max_severity': float(inversions.max() / scale),
        }
    return result


class WasmC2Edge30:
    """Runs local workerd pinned to one CPU using .cache/c2edge30/build/."""
    def __init__(self, cpu, logfile):
        import os
        self.port = official.get_port()
        cfg = logfile.with_suffix('.capnp')
        rel = lambda p: os.path.relpath(p, cfg.parent)
        here = ROOT / 'campaigns/official'
        config = f'''using W = import "/workerd/workerd.capnp";
const config :W.Config = (
 services = [(name="model", worker=(compatibilityDate="2026-12-01", modules=[
 (name="index.mjs", esModule=embed "{rel(here / 'worker.mjs')}"),
 (name="handler.mjs", esModule=embed "{rel(ROOT / 'worker/handler.mjs')}"),
 (name="engine.wasm", wasm=embed "{rel(BUILD / 'engine.wasm')}"),
 (name="artifact.json", json=embed "{rel(BUILD / 'artifact.json')}")],
 bindings=[(name="ARTIFACT_DISK", service="artifacts"), (name="LOCAL_DIAGNOSTICS", text="1")])),
 (name="artifacts", disk=(path="{ROOT}/.cache/artifacts", writable=false))],
 sockets = [(name="http", address="127.0.0.1:{self.port}", http=(), service="model")]
);'''
        cfg.write_text(config)
        self.log = logfile.open('wb')
        self.proc = subprocess.Popen(
            ['taskset', '-c', str(cpu), str(ROOT / 'node_modules/.bin/workerd'), 'serve', str(cfg)],
            stdout=self.log, stderr=self.log,
        )
        self.max_linear_bytes = 0
        deadline = time.monotonic() + 30
        import http.client
        while time.monotonic() < deadline:
            try:
                conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=2)
                conn.request('GET', '/health')
                if conn.getresponse().status == 200:
                    conn.close()
                    return
                conn.close()
            except OSError:
                time.sleep(0.05)
        raise RuntimeError(f'workerd failed to start; see {logfile}')

    def forecast(self, case):
        import http.client
        body = json.dumps(case, allow_nan=False).encode()
        c0 = official.runtime_ns(self.proc.pid)
        t0 = time.perf_counter_ns()
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=120)
        conn.request('POST', '/forecast', body, {'content-type': 'application/json'})
        resp = conn.getresponse()
        raw = resp.read()
        wall_ms = (time.perf_counter_ns() - t0) / 1e6
        cpu_ms = (official.runtime_ns(self.proc.pid) - c0) / 1e6
        lin_hdr = resp.getheader('x-chronos-linear-bytes')
        conn.close()
        if resp.status != 200:
            raise RuntimeError(f'workerd HTTP {resp.status}: {raw.decode(errors="replace")}')
        if lin_hdr:
            self.max_linear_bytes = max(self.max_linear_bytes, int(lin_hdr))
        data = json.loads(raw)
        mem = official.status(self.proc.pid)
        return {
            'values': data['values'],
            'cpu_ms': cpu_ms,
            'wall_ms': wall_ms,
            'memory': {'rss_bytes': mem['VmRSS'], 'peak_rss_bytes': mem['VmHWM']},
            'linear_bytes': int(lin_hdr) if lin_hdr else 0,
        }

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.log.close()


class Capture:
    def __init__(self, backend):
        self.backend, self.calls = backend, []
    def forecast(self, case):
        res = self.backend.forecast(case)
        self.calls.append((case, res))
        return res


original_compute = EvaluationWindow.compute_metrics

def observed_compute(self, predictions, metrics, seasonality, quantile_levels, **kwargs):
    result = original_compute(self, predictions, metrics, seasonality, quantile_levels, **kwargs)
    arrays, _ = self._prepare_arrays(predictions, quantile_levels)
    y, q = arrays['y_true'], arrays['q_pred']
    mask = np.isfinite(y)
    result['_coverage80'] = float(((y >= q[..., 0]) & (y <= q[..., -1]))[mask].mean())
    return result


def summarize(rows, synthetic, max_linear_bytes):
    failures, groups = [], {}
    all_fid = []
    if max_linear_bytes == 0 or max_linear_bytes > WASM_SAFE_CAP_BYTES:
        failures.append(f'wasm linear memory {max_linear_bytes} exceeds cap {WASM_SAFE_CAP_BYTES}')
    for row in rows:
        if row['status'] != 'completed':
            failures.append(f"task status {row['status']}: {row['name']}")
            continue
        fs = row['case_fidelity']
        all_fid.extend(fs)
        for i, f in enumerate(fs):
            if f['asinh_mean'] > 0.05 or f['asinh_max'] > 0.25:
                failures.append(f"asinh fidelity {row['name']} case {i}: mean={f['asinh_mean']:.5f}, max={f['asinh_max']:.5f}")
            if f['floored_mean'] > 0.20 or f['floored_max'] > 1.0:
                failures.append(f"floored fidelity {row['name']} case {i}: mean={f['floored_mean']:.5f}, max={f['floored_max']:.5f}")
        task_stats = {
            name: {k: statistics.mean(f[name][k] for f in fs) for k in ('positions', 'pairs', 'severity')}
            for name in ('python', 'wasm')
        }
        scores = row['windows'][0]['scores']
        for metric in ('SQL', 'WQL', 'MASE'):
            delta = difference(scores['python'].get(metric), scores['wasm'].get(metric))
            if delta is not None and delta > 0.05:
                failures.append(f"task {row['name']} {metric} regression {delta*100:+.2f}%")
        for k in ('positions', 'pairs'):
            if task_stats['wasm'][k] - task_stats['python'][k] > 0.01:
                failures.append(f"task {row['name']} crossing {k} exceeds +1 pp")
        groups.setdefault(row['suite'], []).append((row, task_stats, scores))

    suite_summary = {}
    for suite, items in groups.items():
        s = {'tasks': len(items), 'metrics': {}}
        for metric in ('SQL', 'WQL', 'MASE'):
            deltas = [difference(sc['python'].get(metric), sc['wasm'].get(metric)) for _, _, sc in items]
            finite = [d for d in deltas if d is not None]
            geo = math.expm1(statistics.mean(math.log1p(d) for d in finite)) if finite and all(d > -1 and math.isfinite(d) for d in finite) else None
            worst = max(finite) if finite else None
            s['metrics'][metric] = {'geomean_pct': geo * 100 if geo is not None else None, 'worst_task_pct': worst * 100 if worst is not None else None}
            if any(d == math.inf for d in finite) or (geo is not None and geo > 0.015):
                failures.append(f'{suite} {metric} aggregate regression {geo*100:+.3f}% exceeds 1.5%')
        for k in ('positions', 'pairs', 'severity'):
            delta = statistics.mean(ts['wasm'][k] - ts['python'][k] for _, ts, _ in items)
            s[f'excess_{k}'] = delta
            limit = 0.0025 if k != 'severity' else SEVERITY_ROUNDOFF_FLOOR
            if delta > limit:
                failures.append(f'{suite} excess {k}: {delta:.9g} > {limit}')
        py_cov = statistics.mean(sc['python']['_coverage80'] for _, _, sc in items)
        wa_cov = statistics.mean(sc['wasm']['_coverage80'] for _, _, sc in items)
        add_cov = abs(wa_cov - 0.8) - abs(py_cov - 0.8)
        s['add_coverage_err_pp'] = add_cov * 100
        if add_cov > 0.02:
            failures.append(f'{suite} additional coverage error {add_cov*100:+.2f} pp exceeds 2 pp')
        s['python_cpu_ms_total'] = sum(r['windows'][0]['resources']['python']['cpu_ms_total'] for r, _, _ in items)
        s['wasm_cpu_ms_total'] = sum(r['windows'][0]['resources']['wasm']['cpu_ms_total'] for r, _, _ in items)
        s['wasm_vs_python_cpu_ratio'] = s['wasm_cpu_ms_total'] / s['python_cpu_ms_total'] if s['python_cpu_ms_total'] else None
        suite_summary[suite] = s

    for row in synthetic:
        f = row['fidelity']
        all_fid.append(f)
        if f['asinh_mean'] > 0.05 or f['asinh_max'] > 0.25:
            failures.append(f"synthetic {row['name']} asinh fidelity: mean={f['asinh_mean']:.5f}, max={f['asinh_max']:.5f}")
        if f['floored_mean'] > 0.20 or f['floored_max'] > 1.0:
            failures.append(f"synthetic {row['name']} floored fidelity: mean={f['floored_mean']:.5f}, max={f['floored_max']:.5f}")
        for k in ('positions', 'pairs'):
            if f['wasm'][k] - f['python'][k] > 0.01:
                failures.append(f"synthetic {row['name']} excess crossing {k}: {(f['wasm'][k]-f['python'][k])*100:+.2f} pp")

    return {
        'passed': len(failures) == 0,
        'failures': failures,
        'max_wasm_linear_bytes': max_linear_bytes,
        'wasm_safe_cap_bytes': WASM_SAFE_CAP_BYTES,
        'worst_asinh_error': max(f['asinh_max'] for f in all_fid),
        'worst_floored_error': max(f['floored_max'] for f in all_fid),
        'suites': suite_summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu', type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    panel = json.loads((ROOT / 'campaigns/rfc2/development.json').read_text())
    config = json.loads((BUILD / 'artifact.json').read_text())
    EvaluationWindow.compute_metrics = observed_compute
    py = Capture(official.Python(args.cpu, args.output / 'python.log'))
    wa = Capture(WasmC2Edge30(args.cpu, args.output / 'workerd.log'))
    backends = {'python': py, 'wasm': wa}
    rows, synthetic = [], []
    try:
        for item in panel['tasks']:
            py.calls, wa.calls = [], []
            name = item['definition'].get('dataset_config', item['definition'].get('dataset'))
            print('TASK', item['suite'], name, flush=True)
            row = official.evaluate_task(
                item['suite'], item['definition'],
                SimpleNamespace(**{k: item[k] for k in ('context', 'series_limit', 'window_limit')}),
                backends, io.StringIO(),
            )
            assert len(py.calls) == len(wa.calls)
            row['case_fidelity'] = [fidelity(c, a['values'], b['values']) for (c, a), (_, b) in zip(py.calls, wa.calls)]
            rows.append(row)

        rng = np.random.default_rng(panel['synthetic_seed'])
        for n, h, kind in panel['synthetic_cases']:
            t = np.arange(n)
            x = np.sin(t / 13) + 0.2 * np.cos(t / 7) + rng.normal(0, 0.02, n)
            if kind == 'zero': x[:] = 0
            elif kind == 'constant': x[:] = 1
            elif kind == 'tiny': x = x * 1e-6
            elif kind == 'large': x = x * 1e6
            elif kind == 'intermittent': x = (rng.random(n) < 0.1) * rng.exponential(3, n)
            history = [None if kind == 'missing' and i % 13 < 3 else float(v) for i, v in enumerate(x)]
            case = {'history': history, 'horizon': h}
            ra = py.backend.forecast(case)
            rb = wa.backend.forecast(case)
            synthetic.append({
                'name': f'{kind}/{n}/{h}',
                'fidelity': fidelity(case, ra['values'], rb['values']),
                'python_cpu_ms': ra['cpu_ms'],
                'wasm_cpu_ms': rb['cpu_ms'],
                'wasm_linear_bytes': rb['linear_bytes'],
            })

        summary = summarize(rows, synthetic, wa.backend.max_linear_bytes)
        report = {
            'scope': 'RFC 0005 C2EDGE30 development qualification (local workerd)',
            'artifact': config,
            'wasm_sha256': official.hash_file(BUILD / 'engine.wasm'),
            'summary': summary,
            'tasks': rows,
            'synthetic': synthetic,
        }
        official.write_json(args.output / 'report.json', report)
        print(json.dumps(summary, indent=2), flush=True)
        for s in synthetic:
            f = s['fidelity']
            print(f"SYNTH {s['name']:22s} | asinh_max={f['asinh_max']:.5f} floored_max={f['floored_max']:.5f} py_ms={s['python_cpu_ms']:6.1f} wa_ms={s['wasm_cpu_ms']:6.1f} ratio={s['wasm_cpu_ms']/s['python_cpu_ms']:.2f}x", flush=True)
    finally:
        EvaluationWindow.compute_metrics = original_compute
        py.backend.close()
        wa.backend.close()


if __name__ == '__main__':
    main()
