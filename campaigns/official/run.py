#!/usr/bin/env python3
"""Frozen official-task comparison, independent-series mode, CPU batch=1.

Default is exhaustive windows/items. Explicit limits make a labeled pilot,
not an official leaderboard reproduction. Never fits, selects, or tunes models.
"""
import argparse
import contextlib
import dataclasses
import hashlib
import http.client
import json
import logging
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '90')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '30')
import datasets
import fev
import numpy as np
import pandas as pd
import pyarrow as pa
import yaml
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'campaigns/official'
LOCK = json.loads((HERE / 'lock.json').read_text())
LEVELS = [q / 10 for q in range(1, 10)]
sys.path.insert(0, str(ROOT / 'eval'))
from run import runtime_ns, status, get_port

# Inject immutable revisions into fev's own dataset loader; do not change
# fev's rolling windows, feature generation, scoring, or source data.
load_dataset = datasets.load_dataset

def pinned_load(*args, **kwargs):
    path = kwargs.get('path', args[0] if args else None)
    if path == 'autogluon/chronos_datasets_extra' and kwargs.get('name') in ('ETTm','ETTh'):
        rows=[]
        for region in (1,2):
            name=kwargs['name']
            url=f'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/{LOCK["ett_revision"]}/ETT-small/{name}{region}.csv'
            frame=pd.read_csv(url,parse_dates=['date']).rename(columns={'date':'timestamp'})
            rows.append({'id':f'{name}{region}',**{c:frame[c].tolist() for c in frame.columns}})
        return datasets.Dataset.from_list(rows)
    if path == 'autogluon/chronos_datasets' and kwargs.get('name') == 'm4_quarterly':
        file=hf_hub_download(path,'m4_quarterly/train-00000-of-00001.parquet',repo_type='dataset',revision=LOCK['sources'][path])
        return load_dataset('parquet',data_files=file,split='train',cache_dir=str(ROOT/'.cache/official/hf-datasets'))
    if path in LOCK['sources']:
        kwargs['revision'] = LOCK['sources'][path]
        kwargs['cache_dir'] = str(ROOT / '.cache/official/hf-datasets')
    return load_dataset(*args, **kwargs)

datasets.load_dataset = pinned_load
logging.getLogger('fev').setLevel(logging.ERROR)
logging.getLogger('datasets').setLevel(logging.ERROR)


def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.generic): value = value.item()
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


def write_json(path, value):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def hash_file(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


class Python:
    def __init__(self, cpu, logfile):
        self.log = logfile.open('wb')
        self.proc = subprocess.Popen(['taskset', '-c', str(cpu), str(ROOT / '.cache/venv/bin/python'),
            '-u', str(HERE / 'python_backend.py'), str(ROOT / '.cache/checkpoint')],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, cwd=ROOT)
        line = self.proc.stdout.readline()
        if not line: raise RuntimeError(f'Python initialization failed; see {logfile}')
        self.ready = json.loads(line)
        if not self.ready.get('ready'): raise RuntimeError(str(self.ready))

    def forecast(self, case):
        self.proc.stdin.write(json.dumps(case, allow_nan=False) + '\n')
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line: raise RuntimeError('Python model subprocess exited')
        result = json.loads(line)
        if 'error' in result: raise RuntimeError(result['error'])
        return result

    def close(self):
        self.proc.terminate()
        try: self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait()
        self.log.close()


class Wasm:
    def __init__(self, cpu, logfile):
        self.port = get_port()
        config = f'''using W = import "/workerd/workerd.capnp";
const config :W.Config = (
 services = [(name="model", worker=(compatibilityDate="2026-12-01", modules=[
 (name="index.mjs", esModule=embed "{HERE}/worker.mjs"),
 (name="handler.mjs", esModule=embed "{ROOT}/worker/handler.mjs"),
 (name="engine.wasm", wasm=embed "{ROOT}/.cache/official/build/engine.wasm"),
 (name="artifact.json", json=embed "{ROOT}/.cache/official/build/artifact.json")],
 bindings=[(name="ARTIFACT_DISK",service="artifact"),(name="LOCAL_DIAGNOSTICS",text="1")])),
 (name="artifact",disk=(path="{ROOT}/.cache/artifacts",writable=false))],
 sockets=[(name="http",address="127.0.0.1:{self.port}",http=(),service="model")]);'''
        path = logfile.with_suffix('.capnp')
        for filename in [str(HERE / 'worker.mjs'), str(ROOT / 'worker/handler.mjs'),
                         str(ROOT / '.cache/official/build/engine.wasm'),
                         str(ROOT / '.cache/official/build/artifact.json')]:
            config = config.replace(f'embed "{filename}"', f'embed "{os.path.relpath(filename, path.parent)}"')
        path.write_text(config)
        self.log = logfile.open('wb')
        self.proc = subprocess.Popen(['taskset', '-c', str(cpu), str(ROOT / 'node_modules/.bin/workerd'),
            'serve', str(path)], cwd=ROOT, stdout=self.log, stderr=self.log)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and self.proc.poll() is None:
            try:
                c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=2)
                c.request('GET', '/health'); r=c.getresponse(); r.read(); c.close()
                if r.status == 200: break
            except OSError: time.sleep(.025)
        else: raise RuntimeError(f'workerd initialization failed; see {logfile}')

    def forecast(self, case):
        body = json.dumps(case, allow_nan=False).encode()
        cpu = runtime_ns(self.proc.pid)
        wall = time.perf_counter_ns()
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=120)
        try:
            c.request('POST', '/forecast', body, {'Content-Type': 'application/json'})
            r = c.getresponse(); result = json.loads(r.read())
            elapsed = (time.perf_counter_ns() - wall) / 1e6
            used = (runtime_ns(self.proc.pid) - cpu) / 1e6
            if r.status != 200: raise RuntimeError(f'WASM HTTP {r.status}: {result}')
            if result['quantiles'] != LEVELS: raise RuntimeError('Wrong WASM quantile grid')
            mem = status(self.proc.pid)
            return {'values': result['values'], 'cpu_ms': used, 'wall_ms': elapsed,
                    'memory': {'rss_bytes': mem['VmRSS'], 'peak_rss_bytes': mem['VmHWM'],
                               'linear_bytes': int(r.headers['x-chronos-linear-bytes'])}}
        finally: c.close()

    def close(self):
        self.proc.terminate()
        try: self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait()
        self.log.close()


def gift_task(spec, series_limit=0):
    # The official leaderboard gives the 97 dataset/term combinations.
    # Use original Arrow snapshot, final official rolling windows, and
    # original short-horizon map with medium/long multipliers (10 / 15).
    source, term = spec['dataset'].rsplit('/', 1)
    repo = 'Salesforce/GiftEval'
    revision = LOCK['sources'][repo]
    info = HfApi().dataset_info(repo, revision=revision)
    paths = [s.rfilename for s in info.siblings if s.rfilename.endswith('/data-00000-of-00001.arrow')]
    def normalize(s):
        return s.lower().replace('_with_missing', '').replace('saugeenday', 'saugeen')
    match = [p for p in paths if normalize(p.rsplit('/', 1)[0]) == normalize(source)]
    if not match:
        base = source.rsplit('/', 1)[0]
        match = [p for p in paths if normalize(p.rsplit('/', 1)[0]) == normalize(base)]
    if len(match) != 1: raise ValueError(f'Cannot resolve GIFT dataset {source}: {match}')
    path = hf_hub_download(repo, match[0], repo_type='dataset', revision=revision)
    with pa.memory_map(path, 'r') as file:
        table = pa.ipc.open_stream(file).read_all()
    import pyarrow.compute as pc
    targets_column = table.column('target')
    if pa.types.is_fixed_size_list(targets_column.type) or pa.types.is_list(targets_column.type.value_type):
        targets_column = pc.list_flatten(targets_column)
    min_len = int(pc.min(pc.list_value_length(targets_column)).as_py())
    total_rows = len(table)
    if series_limit and total_rows > series_limit:
        ids = table.column('item_id').to_pylist()
        keep=sorted(range(total_rows), key=lambda i:hashlib.sha256(str(ids[i]).encode()).digest())[:series_limit]
        table=table.take(pa.array(keep))
    data = table.to_pylist()
    freq = data[0]['freq']
    import re
    unit = re.match(r'\d*([A-Z]+)', freq.upper()).group(1)
    unit = {'YE':'A','QE':'Q','ME':'M'}.get(unit,unit)
    if source.startswith('m4_'):
        h = {'A':6,'Y':6,'Q':8,'M':18,'W':13,'D':14,'H':48}[unit]
    else: h = {'M':12,'W':8,'D':30,'H':48,'T':48,'S':60}[unit]
    h *= {'short':1,'medium':10,'long':15}[term]
    lag = {'A':1,'Y':1,'Q':4,'M':12,'W':1,'D':7,'H':24,'T':1440 // int(''.join(c for c in freq if c.isdigit()) or 1),'S':60}[unit]
    rows=[]
    for entry in data:
        values = entry['target']
        multi = bool(values and isinstance(values[0], list))
        targets = values if multi else [values]
        row = {'id': str(entry['item_id'])}
        length = len(targets[0])
        start = entry['start']
        if isinstance(start, list): start=start[0]
        pfreq = re.sub(r'^(\d*)(H|T|S)(?=-|$)', lambda m:m[1]+{'H':'h','T':'min','S':'s'}[m[2]],freq)
        pfreq = re.sub(r'^A(?=-|$)','YE',pfreq)
        pfreq = re.sub(r'^Q(?=-|$)','QE',pfreq)
        if pfreq == 'M': pfreq='ME'
        row['timestamp'] = pd.date_range(pd.Timestamp(start), periods=length, freq=pfreq).to_list()
        row.update({f'target_{i}': value for i,value in enumerate(targets)})
        rows.append(row)
    ds = datasets.Dataset.from_list(rows)
    windows = 1 if source.startswith('m4_') else min(20, max(1, math.ceil(.1 * min_len / h)))
    task = fev.Task(dataset_path=path, horizon=h, num_windows=windows, seasonality=lag,
                    target=[f'target_{i}' for i in range(len(targets))],
                    quantile_levels=LEVELS, eval_metric='WQL', extra_metrics=['MASE'],task_name=spec['dataset'])
    task._full_dataset=ds.with_format('numpy')
    task._campaign_original_rows=total_rows
    return task


def all_specs(suite):
    if suite == 'gift-eval':
        return json.loads((HERE / 'manifests/gift-eval.json').read_text())
    return yaml.safe_load((HERE / f'manifests/{suite}.yaml').read_text())['tasks']


def evaluate_task(suite, spec, args, backends, rawfile):
    record = {'suite': suite, 'definition': spec, 'name': spec.get('dataset_config',spec.get('dataset')),
              'status': 'started', 'windows': [], 'exclusions': [], 'adaptations': []}
    task = gift_task(spec, args.series_limit) if suite == 'gift-eval' else fev.Task(**spec)
    if task.horizon > 1024:
        record.update(status='unsupported', reason=f'horizon {task.horizon} exceeds benchmark-engine 1024')
        return record
    if task.known_dynamic_columns or task.past_dynamic_columns or task.static_columns:
        record['adaptations'].append('Covariates not provided to either model; independent-series comparison, not the official covariate-aware task')
    data=task.load_full_dataset(num_proc=1)
    record['dataset_rows']=getattr(task,'_campaign_original_rows',len(data))
    if record['dataset_rows']>len(data):
        record['adaptations'].append(f'Hash-selected pilot subset: {len(data)} of {record["dataset_rows"]} dataset items')
    record['dataset_fingerprint']=getattr(task,'_dataset_fingerprint',None)
    if len(task.target_columns)>1:
        record['adaptations'].append('Each target forecast independently; neither model uses group/cross-learning')
    record['adaptations'].append(f'Model context capped at {args.context} for both; scorer retains fev window/seasonality semantics')
    if args.series_limit and len(data)>args.series_limit:
        order=sorted(range(len(data)),key=lambda i:hashlib.sha256(str(data[i][task.id_column]).encode()).digest())
        data=data.select(order[:args.series_limit]);task._full_dataset=data
        record['adaptations'].append(f'Hash-selected pilot subset: {args.series_limit} dataset items')
    windows=list(task.iter_windows(num_proc=1))
    if args.window_limit and len(windows)>args.window_limit:
        record['adaptations'].append(f'Pilot uses final {args.window_limit} of {len(windows)} rolling windows')
        windows=windows[-args.window_limit:]
    metrics=[*task.metrics]
    if not any(type(m).__name__=='SQL' for m in metrics):
        from fev.metrics import get_metric
        metrics.append(get_metric('SQL'))
    for wi,window in enumerate(windows):
        past,_=window.get_input_data();truth=window.get_ground_truth()
        valid=[]
        for i,(row,future) in enumerate(zip(past,truth)):
            reason=None
            for col in task.target_columns:
                x=np.asarray(row[col][-args.context:],dtype=np.float32);actual=np.asarray(future[col],dtype=np.float64)
                if not len(x) or np.isinf(x).any() or not np.isfinite(x).any():reason='empty/entirely missing history or infinite value (partial NaNs supported)';break
                if np.isinf(actual).any() or not np.isfinite(actual).any():reason='infinite or entirely missing truth';break
            if reason: record['exclusions'].append({'window':str(window.cutoff),'item':str(row[task.id_column]),'reason':reason})
            else: valid.append(i)
        if not valid:
            record['windows'].append({'cutoff':str(window.cutoff),'status':'no_eligible_items'});continue
        ids={str(past[i][task.id_column]) for i in valid}
        selected=window.full_dataset.select([i for i,row in enumerate(window.full_dataset) if str(row[task.id_column]) in ids])
        window=dataclasses.replace(window,full_dataset=selected)
        past,_=window.get_input_data()
        predictions={k:{col:[] for col in task.target_columns} for k in backends}
        timings={k:[] for k in backends}
        fidelity=[]
        for i,row in enumerate(past):
            for col in task.target_columns:
                case={'history':[float(x) if np.isfinite(x) else None for x in np.asarray(row[col][-args.context:],dtype=np.float32)],'horizon':task.horizon}
                results={}
                order=list(backends)
                if i%2: order.reverse()
                for name in order:
                    r=backends[name].forecast(case)
                    arr=np.asarray(r['values'])
                    if arr.shape!=(task.horizon,9) or not np.isfinite(arr).all():raise RuntimeError(f'{name}: malformed/nonfinite forecast')
                    predictions[name][col].append({'predictions':arr[:,4].tolist(),**{str(q):arr[:,j].tolist() for j,q in enumerate(LEVELS)}})
                    results[name]=r;timings[name].append({k:r[k] for k in ('cpu_ms','wall_ms','memory')})
                a=np.asarray(results['python']['values']);b=np.asarray(results['wasm']['values'])
                observed=np.array([x for x in case['history'] if x is not None])
                scale=(float(np.std(observed)) if len(observed) else 1.0) or 1e-5
                e=np.abs(a-b)/scale
                fidelity.append({'mean_normalized':float(e.mean()),'max_normalized':float(e.max()),
                    'crossing_python':float(np.any(np.diff(a,axis=1)<0,axis=1).mean()),
                    'crossing_wasm':float(np.any(np.diff(b,axis=1)<0,axis=1).mean())})
                rawfile.write(json.dumps(clean({'suite':suite,'task':record['name'],'cutoff':str(window.cutoff),'item':str(row[task.id_column]),'target':col,'context':len(case['history']),'horizon':task.horizon,'fidelity':fidelity[-1], 'python':timings['python'][-1],'wasm':timings['wasm'][-1]}))+'\n');rawfile.flush()
        scores={}
        for name,bycol in predictions.items():
            pred=datasets.DatasetDict({col:datasets.Dataset.from_list(rows) for col,rows in bycol.items()})
            scores[name]=window.compute_metrics(pred,metrics,task.seasonality,LEVELS)
        record['windows'].append({'cutoff':str(window.cutoff),'items':len(past),'targets':len(task.target_columns),'scores':scores,
            'fidelity':{'mean_case_normalized':statistics.mean(f['mean_normalized'] for f in fidelity),'worst_normalized':max(f['max_normalized'] for f in fidelity),
                        'crossing_python':statistics.mean(f['crossing_python'] for f in fidelity),'crossing_wasm':statistics.mean(f['crossing_wasm'] for f in fidelity)},
            'resources':{name:{'forecasts':len(v),'cpu_ms_total':sum(x['cpu_ms'] for x in v),'wall_ms_total':sum(x['wall_ms'] for x in v),
                'cpu_ms_median':statistics.median(x['cpu_ms'] for x in v),'wall_ms_p95':float(np.quantile([x['wall_ms'] for x in v],.95)),
                'peak_rss_bytes':max(x['memory']['peak_rss_bytes'] for x in v),'rss_bytes_final':v[-1]['memory']['rss_bytes']} for name,v in timings.items()}})
    success=[w for w in record['windows'] if 'scores' in w]
    record['status']='completed' if success else 'no_eligible_windows'
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=['all','fev-bench','chronos-benchmark-ii','gift-eval'],default='all')
    p.add_argument('--series-limit',type=int,default=0)
    p.add_argument('--window-limit',type=int,default=0)
    p.add_argument('--context',type=int,default=512,choices=[512,8192])
    p.add_argument('--cpu',type=int,default=8)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--task',help='optional exact dataset config for debugging')
    p.add_argument('--retry-errors',action='store_true',help='retry infrastructure errors only, preserving the original attempts')
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    report={'scope':'Official-task independent-series comparison, not headline full-cross-learning leaderboard reproduction',
      'revision':subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip(),'lock':LOCK,
      'configuration':{k:v for k,v in vars(args).items() if k!='retry_errors'}|{'output':str(out)},'pilot':bool(args.series_limit or args.window_limit),
      'platform':platform.uname()._asdict(),'fev_version':fev.__version__, 'artifact':json.loads((ROOT/'.cache/official/build/artifact.json').read_text()),
      'wasm_sha256':hash_file(ROOT/'.cache/official/build/engine.wasm'),'tasks':[]}
    done=out/'report.json'
    previous=json.loads(done.read_text()) if done.exists() else None
    if previous:
        if previous['configuration']!=clean(report['configuration']) or previous['wasm_sha256']!=report['wasm_sha256']:
            raise ValueError('Refusing to resume a different campaign configuration')
        report=previous
    if args.retry_errors:
        failures=[r for r in report['tasks'] if r['status']=='error']
        report.setdefault('infrastructure_attempts',[]).extend(failures)
        report['tasks']=[r for r in report['tasks'] if r['status']!='error']
    backend={}
    try:
        backend['python']=Python(args.cpu,out/'python.log');backend['wasm']=Wasm(args.cpu,out/'workerd.log')
        report['python_initialization']=backend['python'].ready
        report['cold_probe']={}
        probe={'history':[float(i%7) for i in range(16)],'horizon':1}
        for name,b in backend.items():
            cold=b.forecast(probe);report['cold_probe'][name]={k:cold[k] for k in ('cpu_ms','wall_ms','memory')}
            b.forecast({'history':[math.sin(i/7) for i in range(512)],'horizon':64})
        write_json(done,report)
        keys={(r['suite'],json.dumps(r['definition'],sort_keys=True)) for r in report['tasks']}
        with (out/'requests.jsonl').open('a') as raw:
            for suite in ['chronos-benchmark-ii','fev-bench','gift-eval'] if args.suite=='all' else [args.suite]:
                for spec in all_specs(suite):
                    name=spec.get('dataset_config',spec.get('dataset'))
                    if args.task and name!=args.task: continue
                    if (suite,json.dumps(spec,sort_keys=True)) in keys: continue
                    print(f'START {suite} {name}',flush=True)
                    st=time.monotonic()
                    try:r=evaluate_task(suite,spec,args,backend,raw)
                    except Exception as exc:
                        import traceback
                        r={'suite':suite,'name':name,'definition':spec,'status':'error','error':str(exc),'traceback':traceback.format_exc()}
                    r['campaign_wall_seconds']=time.monotonic()-st
                    report['tasks'].append(r);write_json(done,report)
                    print(f'{r["status"].upper()} {suite} {name} {time.monotonic()-st:.1f}s',flush=True)
    finally:
        for b in backend.values(): b.close()
        write_json(done,report)
    return 0


if __name__=='__main__':
    sys.exit(main())
