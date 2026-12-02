#!/usr/bin/env python3
"""Independent GIFT-Eval P0 transfer check; never emits a speed metric."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'eval'))
from quality import evaluate  # noqa: E402
from reference import LOCK as MODEL_LOCK, MODEL, verify  # noqa: E402
from run import serve  # noqa: E402
from workloads import QUANTILES, digest  # noqa: E402

LOCK_PATH = ROOT / 'campaigns/gift-lock.json'
LOCK = json.loads(LOCK_PATH.read_text())
CACHE = ROOT / '.cache/gift'


def fetch(dataset, checksum):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f'{dataset.replace("/", "-")}.arrow'
    if path.exists() and digest(path) == checksum:
        return path
    url = (f"https://huggingface.co/datasets/{LOCK['dataset']}/resolve/"
           f"{LOCK['revision']}/{dataset}/data-00000-of-00001.arrow")
    temp = path.with_suffix('.part')
    try:
        with urllib.request.urlopen(url, timeout=120) as response, temp.open('wb') as out:
            shutil.copyfileobj(response, out)
        if digest(temp) != checksum:
            raise ValueError(f'{dataset}: unexpected Arrow checksum')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def inputs():
    import pyarrow as arrow

    for dataset, metadata in LOCK['datasets'].items():
        path = fetch(dataset, metadata['sha256'])
        horizon = metadata['horizon']
        cases = []
        with arrow.memory_map(str(path), 'r') as src:
            table = arrow.ipc.open_stream(src).read_all()
            dtype = table.schema.field('target').type
            if not arrow.types.is_list(dtype) or not arrow.types.is_floating(dtype.value_type):
                raise ValueError(f'{dataset}: expected univariate floating point target lists')
            frequency = metadata.get('frequency', dataset.split('/')[-1])
            if set(table['freq'].to_pylist()) != {frequency}:
                raise ValueError(f'{dataset}: unexpected sampling frequency')
            for key, target in zip(table['item_id'], table['target']):
                key = f'{dataset}/{key.as_py()}'
                # Use the final official short-horizon test window, with
                # up to 512 immediately preceding contiguous observations.
                # Do not impute gaps or replace any future labels.
                values = target.as_py()[-(LOCK['history'] + horizon):]
                hist, future = values[:-horizon], values[-horizon:]
                if len(hist) < 16 or any(v is None or not math.isfinite(v) for v in future):
                    continue
                last_gap = max((i for i, v in enumerate(hist) if v is None or not math.isfinite(v)), default=-1)
                hist = hist[last_gap + 1:]
                if len(hist) < 16:
                    continue
                cases.append({'id': key, 'history': hist, 'actual': future, 'horizon': horizon,
                              'category': dataset, 'lag': metadata['lag']})
        if len(cases) < LOCK['seriesPerDataset']:
            raise ValueError(f'{dataset}: insufficient eligible series')
        cases.sort(key=lambda c: hashlib.sha256(('chronos-gift-v1/' + c['id']).encode()).digest())
        yield from cases[:LOCK['seriesPerDataset']]


def references(cases):
    import torch
    from chronos import Chronos2Pipeline

    if importlib.metadata.version('chronos-forecasting') != '2.3.2' or torch.__version__ != '2.8.0+cpu':
        raise ValueError('Use the pinned reference environment')
    verify()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pipeline = Chronos2Pipeline.from_pretrained(MODEL, device_map='cpu', dtype=torch.float32,
        attn_implementation='eager', local_files_only=True)
    for case in cases:
        values, _ = pipeline.predict_quantiles(torch.tensor([[case['history']]], dtype=torch.float32),
            prediction_length=case['horizon'], batch_size=1, quantile_levels=list(QUANTILES))
        case['reference'] = values[0][0].tolist()
    return {'source': LOCK, 'model': MODEL_LOCK, 'corpus_sha256': digest(LOCK_PATH),
            'torch': torch.__version__, 'quantiles': QUANTILES, 'cases': cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument('--prepare', action='store_true', help='generate FP32 reference only')
    args = parser.parse_args()
    path = CACHE / 'reference-v1.json'
    if args.prepare:
        temp = path.with_suffix('.part')
        ref = references(list(inputs()))
        temp.write_text(json.dumps(ref, separators=(',', ':'), allow_nan=False) + '\n')
        temp.replace(path)
        print(f'{len(ref["cases"])} cases; sha256={digest(path)}')
        return 0
    expected = json.loads((ROOT / 'campaigns/gift-reference-lock.json').read_text())['sha256']
    if digest(path) != expected:
        raise ValueError('Pinned GIFT reference digest mismatch')
    cases = json.loads(path.read_text())['cases']
    out = ROOT / '.cache/receipts' / f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}-gift'
    out.mkdir(parents=True)
    with serve(args.cpu, out / 'workerd.log') as server:
        forecasts = {case['id']: server.forecast(case)[0] for case in cases}
    quality = evaluate(cases, forecasts)
    receipt = {'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
               'scope': 'Independent 64-window GIFT-Eval subset; no timing or full benchmark score',
               'reference_sha256': expected,
               'wasm_sha256': digest(ROOT / 'worker/generated/engine.wasm'),
               'artifact': json.loads((ROOT / 'worker/generated/artifact.json').read_text()),
               'quality': quality}
    (out / 'result.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    print(f'Quality {"passed" if quality["passed"] else "failed"} ({len(cases)} cases); receipt: {out.relative_to(ROOT)}/result.json')
    return 0 if quality['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
