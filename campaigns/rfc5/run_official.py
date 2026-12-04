#!/usr/bin/env python3
"""RFC 0005 Milestone 2 full official public campaign runner for C2EDGE30 in local workerd.

Runs all 224 tasks across Chronos Benchmark II (27), fev-bench (100), and GIFT-Eval (97)
in independent-series mode, scoring both official fev metrics (SQL, WQL, MASE, 80% coverage)
and RFC 0005 prospective fidelity (asinh-space, scale-floored, crossings, memory, CPU).
"""
import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from campaigns.rfc5 import evaluate as r5
from fev.task import EvaluationWindow

official = r5.official


def summarize_campaign(tasks, max_linear_bytes):
    by_suite = {}
    all_fid = []
    status_counts = {}
    for row in tasks:
        st = row.get('status', 'unknown')
        status_counts[st] = status_counts.get(st, 0) + 1
        if st != 'completed':
            continue
        fs = row.get('case_fidelity', [])
        all_fid.extend(fs)
        scores = row['windows'][0]['scores']
        task_stats = {
            name: {k: statistics.mean(f[name][k] for f in fs) for k in ('positions', 'pairs', 'severity')}
            for name in ('python', 'wasm')
        }
        by_suite.setdefault(row['suite'], []).append((row, task_stats, scores))

    suites = {}
    for suite, items in by_suite.items():
        s = {'completed_tasks': len(items), 'metrics': {}}
        for metric in ('SQL', 'WQL', 'MASE'):
            deltas = [r5.difference(sc['python'].get(metric), sc['wasm'].get(metric)) for _, _, sc in items]
            finite = [d for d in deltas if d is not None and math.isfinite(d)]
            geo = math.expm1(statistics.mean(math.log1p(d) for d in finite)) if finite and all(d > -1 for d in finite) else None
            worst = max(finite) if finite else None
            worst_task = None
            if worst is not None:
                for row, _, sc in items:
                    d = r5.difference(sc['python'].get(metric), sc['wasm'].get(metric))
                    if d == worst:
                        worst_task = row['name']
                        break
            over_5pct = sum(1 for d in finite if d > 0.05)
            s['metrics'][metric] = {
                'evaluated_tasks': len(finite),
                'geomean_pct': geo * 100 if geo is not None else None,
                'worst_task_pct': worst * 100 if worst is not None else None,
                'worst_task': worst_task,
                'tasks_over_5pct': over_5pct,
            }
        for k in ('positions', 'pairs', 'severity'):
            s[f'excess_{k}'] = statistics.mean(ts['wasm'][k] - ts['python'][k] for _, ts, _ in items)
        py_cov = statistics.mean(sc['python']['_coverage80'] for _, _, sc in items)
        wa_cov = statistics.mean(sc['wasm']['_coverage80'] for _, _, sc in items)
        s['add_coverage_err_pp'] = (abs(wa_cov - 0.8) - abs(py_cov - 0.8)) * 100
        s['forecasts'] = sum(r['windows'][0]['resources']['wasm']['forecasts'] for r, _, _ in items)
        s['python_cpu_ms_total'] = sum(r['windows'][0]['resources']['python']['cpu_ms_total'] for r, _, _ in items)
        s['wasm_cpu_ms_total'] = sum(r['windows'][0]['resources']['wasm']['cpu_ms_total'] for r, _, _ in items)
        s['wasm_vs_python_cpu_ratio'] = s['wasm_cpu_ms_total'] / s['python_cpu_ms_total'] if s['python_cpu_ms_total'] else None
        suites[suite] = s

    return {
        'status_counts': status_counts,
        'max_wasm_linear_bytes': max_linear_bytes,
        'wasm_safe_cap_bytes': r5.WASM_SAFE_CAP_BYTES,
        'total_cases_scored': len(all_fid),
        'mean_asinh_error': statistics.mean(f['asinh_mean'] for f in all_fid) if all_fid else None,
        'p99_asinh_max': float(sorted(f['asinh_max'] for f in all_fid)[int(0.99 * (len(all_fid) - 1))]) if all_fid else None,
        'worst_asinh_error': max(f['asinh_max'] for f in all_fid) if all_fid else None,
        'worst_floored_error': max(f['floored_max'] for f in all_fid) if all_fid else None,
        'suites': suites,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', choices=['all', 'chronos-benchmark-ii', 'fev-bench', 'gift-eval'], default='all')
    p.add_argument('--series-limit', type=int, default=16)
    p.add_argument('--window-limit', type=int, default=1)
    p.add_argument('--context', type=int, default=512, choices=[512, 8192])
    p.add_argument('--cpu', type=int, default=8)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    artifact = json.loads((r5.BUILD / 'artifact.json').read_text())
    wasm_sha256 = official.hash_file(r5.BUILD / 'engine.wasm')
    report = {
        'scope': f'RFC 0005 Milestone 2 official public campaign (C2EDGE30, context={args.context})',
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, cwd=ROOT).strip(),
        'lock': official.LOCK,
        'configuration': {
            'suite': args.suite,
            'series_limit': args.series_limit,
            'window_limit': args.window_limit,
            'context': args.context,
            'cpu': args.cpu,
            'output': str(out),
        },
        'platform': platform.uname()._asdict(),
        'artifact': artifact,
        'wasm_sha256': wasm_sha256,
        'tasks': [],
    }
    done_path = out / 'report.json'
    if done_path.exists():
        prev = json.loads(done_path.read_text())
        if prev['configuration'] == report['configuration'] and prev['wasm_sha256'] == wasm_sha256:
            report = prev

    EvaluationWindow.compute_metrics = r5.observed_compute
    py = r5.Capture(official.Python(args.cpu, out / 'python.log'))
    wa = r5.Capture(r5.WasmC2Edge30(args.cpu, out / 'workerd.log'))
    backends = {'python': py, 'wasm': wa}
    done_keys = {(r['suite'], json.dumps(r['definition'], sort_keys=True)) for r in report['tasks']}
    try:
        # Warmup probe
        probe = {'history': [float(i % 7) for i in range(16)], 'horizon': 1}
        py.backend.forecast(probe)
        wa.backend.forecast(probe)

        with (out / 'requests.jsonl').open('a') as raw:
            suites = ['chronos-benchmark-ii', 'fev-bench', 'gift-eval'] if args.suite == 'all' else [args.suite]
            for suite in suites:
                for spec in official.all_specs(suite):
                    key = (suite, json.dumps(spec, sort_keys=True))
                    if key in done_keys:
                        continue
                    name = spec.get('dataset_config', spec.get('dataset'))
                    py.calls, wa.calls = [], []
                    st = time.monotonic()
                    try:
                        row = official.evaluate_task(suite, spec, args, backends, raw)
                        assert len(py.calls) == len(wa.calls)
                        row['case_fidelity'] = [
                            r5.fidelity(c, a['values'], b['values'])
                            for (c, a), (_, b) in zip(py.calls, wa.calls)
                        ]
                    except Exception as exc:
                        row = {
                            'suite': suite,
                            'name': name,
                            'definition': spec,
                            'status': 'error',
                            'error': str(exc),
                            'traceback': traceback.format_exc(),
                        }
                    dt = time.monotonic() - st
                    row['campaign_wall_seconds'] = dt
                    report['tasks'].append(row)
                    report['summary'] = summarize_campaign(report['tasks'], wa.backend.max_linear_bytes)
                    official.write_json(done_path, report)
                    print(f'{row["status"].upper():9s} {suite:20s} {name:34s} {dt:5.1f}s (done={len(report["tasks"])})', flush=True)
        report['summary'] = summarize_campaign(report['tasks'], wa.backend.max_linear_bytes)
        official.write_json(done_path, report)
        print(json.dumps(report['summary'], indent=2), flush=True)
    finally:
        EvaluationWindow.compute_metrics = r5.original_compute
        py.backend.close()
        wa.backend.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
