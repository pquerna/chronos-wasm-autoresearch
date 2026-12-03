#!/usr/bin/env python3
"""RFC2 development diagnostics. Never reads a promotion holdout or changes outputs."""
import argparse
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('official_campaign', ROOT/'campaigns/official/run.py')
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)
from fev.task import EvaluationWindow


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def difference(a, b):
    """Relative regression, with zero and undefined scores handled explicitly."""
    if a is None or b is None or not math.isfinite(a) or not math.isfinite(b):
        return None
    if a == 0:
        return 0.0 if b == 0 else math.inf
    return b/a - 1


def fidelity(case, a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape == (case['horizon'], 9)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    observed = np.array([x for x in case['history'] if x is not None], dtype=np.float64)
    assert len(observed)
    scale = float(observed.std()) or 1e-5
    e = np.abs(a-b)/scale
    result = {'mean': float(e.mean()), 'max': float(e.max())}
    for name, arr in [('python', a), ('wasm', b)]:
        inversions = np.maximum(-np.diff(arr, axis=1), 0)
        result[name] = {'positions': float(np.any(inversions > 0, axis=1).mean()),
            'pairs': float((inversions > 0).mean()),
            'severity': float(inversions.sum(axis=1).mean()/scale),
            'max_severity': float(inversions.max()/scale)}
    return result


class Capture:
    def __init__(self, backend):
        self.backend, self.calls = backend, []
    def forecast(self, case):
        result = self.backend.forecast(case)
        self.calls.append((case, result))
        return result


original_compute = EvaluationWindow.compute_metrics

def observed_compute(self, predictions, metrics, seasonality, quantile_levels, **kwargs):
    # fev's original metrics are returned unchanged. Coverage is an extra diagnostic.
    result = original_compute(self, predictions, metrics, seasonality, quantile_levels, **kwargs)
    arrays, _ = self._prepare_arrays(predictions, quantile_levels)
    y, q = arrays['y_true'], arrays['q_pred']
    mask = np.isfinite(y)
    result['_coverage80'] = float(((y >= q[..., 0]) & (y <= q[..., -1]))[mask].mean())
    return result


def summarize(rows, synthetic):
    failures, groups = [], {}
    all_fidelity = []
    for row in rows:
        if row['status'] != 'completed':
            failures.append(f"task status {row['status']}: {row['definition']}")
            continue
        fs = row['case_fidelity']; all_fidelity.extend(fs)
        for i, f in enumerate(fs):
            if f['mean'] > .20 or f['max'] > 1.0:
                failures.append(f"fidelity {row['name']} case {i}: mean={f['mean']:.6g}, max={f['max']:.6g}")
        task_stats = {name: {k: statistics.mean(f[name][k] for f in fs)
                            for k in ('positions','pairs','severity')} for name in ('python','wasm')}
        scores = row['windows'][0]['scores']
        for metric in ('SQL','WQL','MASE'):
            delta = difference(scores['python'].get(metric), scores['wasm'].get(metric))
            if delta is not None and delta > .05:
                failures.append(f"task {row['name']} {metric} regression {delta:.6g}")
        for k in ('positions','pairs'):
            if task_stats['wasm'][k]-task_stats['python'][k] > .01:
                failures.append(f"task {row['name']} crossing {k} exceeds +1 pp")
        group = groups.setdefault(row['suite'], [])
        group.append((task_stats, scores))
    for suite, tasks in groups.items():
        for metric in ('SQL','WQL','MASE'):
            deltas = [difference(scores['python'].get(metric), scores['wasm'].get(metric)) for _,scores in tasks]
            # Undefined scores remain in the report; never drop an asymmetrically undefined pair.
            for _,scores in tasks:
                a,b=scores['python'].get(metric),scores['wasm'].get(metric)
                if (a is None or not math.isfinite(a)) != (b is None or not math.isfinite(b)):
                    failures.append(f'{suite} asymmetric undefined {metric}')
            finite = [d for d in deltas if d is not None]
            geo = math.expm1(statistics.mean(math.log1p(d) for d in finite)) if finite and all(d > -1 and math.isfinite(d) for d in finite) else None
            if any(d == math.inf for d in finite) or (geo is not None and geo > .01):
                failures.append(f'{suite} {metric} aggregate regression exceeds 1%')
        for k in ('positions','pairs','severity'):
            delta = statistics.mean(t['wasm'][k]-t['python'][k] for t,_ in tasks)
            if delta > (.0025 if k != 'severity' else 0):
                failures.append(f'{suite} excess {k}: {delta:.9g}')
        py_cov=statistics.mean(s['python']['_coverage80'] for _,s in tasks)
        wa_cov=statistics.mean(s['wasm']['_coverage80'] for _,s in tasks)
        if abs(wa_cov-.8)-abs(py_cov-.8) > .02:
            failures.append(f'{suite} additional coverage error exceeds 2 pp')
    for row in synthetic:
        f=row['fidelity']; all_fidelity.append(f)
        if f['mean'] > .20 or f['max'] > 1.0:
            failures.append(f"synthetic {row['name']} fidelity: mean={f['mean']:.6g}, max={f['max']:.6g}")
        for k in ('positions','pairs'):
            if f['wasm'][k]-f['python'][k] > .01:
                failures.append(f"synthetic {row['name']} excess crossing {k}")
    excess = [statistics.mean(t['wasm']['positions']-t['python']['positions'] for t,_ in tasks)*100 for tasks in groups.values()]
    return {'failures':failures,'raw_crossing_excess_pp':max([0.0,*excess]),
            'worst_standardized_error':max(f['max'] for f in all_fidelity),
            'diagnostic_only':True,'promotion_qualified':False,
            'undefined_metrics':'Retained in task scores; symmetric undefined pairs reported, asymmetric undefined fails'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    panel=json.loads((HERE/'development.json').read_text())
    config=json.loads((ROOT/'.cache/official/build/artifact.json').read_text())
    backends={};rows=[];synthetic=[];ledger=[]
    report={'scope':panel['scope'],'panel_sha256':official.hash_file(HERE/'development.json'),
            'artifact':config,'wasm_sha256':official.hash_file(ROOT/'.cache/official/build/engine.wasm'),
            'tasks':rows,'synthetic':synthetic}
    EvaluationWindow.compute_metrics=observed_compute
    try:
        backends={'python':Capture(official.Python(8,args.output/'python.log')),
                  'wasm':Capture(official.Wasm(8,args.output/'workerd.log'))}
        for item in panel['tasks']:
            for b in backends.values(): b.calls=[]
            print('TASK',item['suite'],item['definition'].get('dataset_config',item['definition'].get('dataset')),flush=True)
            row=official.evaluate_task(item['suite'],item['definition'],SimpleNamespace(**{k:item[k] for k in ('context','series_limit','window_limit')}),backends,io.StringIO())
            assert len(backends['python'].calls)==len(backends['wasm'].calls)
            row['case_fidelity']=[]
            task_cases=[]
            for (case,a),(other,b) in zip(backends['python'].calls,backends['wasm'].calls):
                assert canonical(case)==canonical(other)
                row['case_fidelity'].append(fidelity(case,a['values'],b['values']))
                task_cases.append(digest(case))
            ledger.append({'task':digest(item),'case_hashes':task_cases,'exclusions':row['exclusions'],'status':row['status']})
            rows.append(row)
            official.write_json(args.output/'report.json',report)
        rng=np.random.default_rng(panel['synthetic_seed'])
        for n,h,kind in panel['synthetic_cases']:
            t=np.arange(n);x=np.sin(t/13)+.2*np.cos(t/7)+rng.normal(0,.02,n)
            if kind=='zero':x[:]=0
            elif kind=='constant':x[:]=1
            elif kind=='tiny':x=x*1e-6
            elif kind=='large':x=x*1e6
            elif kind=='intermittent':x=(rng.random(n)<.1)*rng.exponential(3,n)
            history=[None if kind=='missing' and i%13<3 else float(v) for i,v in enumerate(x)]
            case={'history':history,'horizon':h}
            results={name:b.forecast(case) for name,b in backends.items()}
            synthetic.append({'name':f'{kind}/{n}/{h}','case_hash':digest(case),
                'fidelity':fidelity(case,results['python']['values'],results['wasm']['values'])})
        report['summary']=summarize(rows,synthetic)
        report['ledger']=ledger
        expected=ROOT/'.auto/rfc2-development-ledger.json'
        frozen={'panel_sha256':report['panel_sha256'],'ledger':ledger,'synthetic':[r['case_hash'] for r in synthetic]}
        if expected.exists():
            assert json.loads(expected.read_text())==frozen,'Development eligibility/input ledger changed'
        else:
            official.write_json(expected,frozen)
        official.write_json(args.output/'report.json',report)
        print(json.dumps(report['summary'],indent=2),flush=True)
        if report['summary']['failures']:
            raise SystemExit('Quality gates failed; no primary metric emitted. Diagnostic attempt only.')
        print(f"METRIC raw_crossing_excess_pp={report['summary']['raw_crossing_excess_pp']:.12g}")
        print(f"METRIC worst_standardized_error={report['summary']['worst_standardized_error']:.12g}")
    finally:
        EvaluationWindow.compute_metrics=original_compute
        for b in backends.values():b.backend.close()

if __name__=='__main__':main()
