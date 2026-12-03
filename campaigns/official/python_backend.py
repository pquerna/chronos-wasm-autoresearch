#!/usr/bin/env python3
"""Isolated stock FP32 process. No dataset, benchmark or WASM imports."""
import json
import os
import resource
import sys
import time

started = time.perf_counter()
import torch
from chronos import Chronos2Pipeline

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
t0 = time.perf_counter()
c0 = time.process_time()
pipeline = Chronos2Pipeline.from_pretrained(sys.argv[1], device_map='cpu', dtype=torch.float32,
    attn_implementation='eager', local_files_only=True)
levels = [q / 10 for q in range(1, 10)]

def memory():
    rss = 0
    for line in open('/proc/self/status'):
        if line.startswith('VmRSS:'):
            rss = int(line.split()[1]) * 1024
    return {'rss_bytes': rss, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}

print(json.dumps({'ready': True, 'pid': os.getpid(), 'init_wall_ms': (time.perf_counter()-t0)*1000,
    'init_cpu_ms': (time.process_time()-c0)*1000, 'import_and_init_wall_ms': (time.perf_counter()-started)*1000,
    'memory': memory(), 'torch': torch.__version__}), flush=True)
for line in sys.stdin:
    try:
        case = json.loads(line)
        if case.get('stop'):
            break
        t0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        tensor = torch.tensor([[[float('nan') if x is None else x for x in case['history']]]], dtype=torch.float32)
        values, _ = pipeline.predict_quantiles(tensor, prediction_length=case['horizon'],
            batch_size=1, quantile_levels=levels, context_length=len(case['history']),
            cross_learning=False, limit_prediction_length=False)
        output = values[0][0].tolist()
        response = {'values': output, 'cpu_ms': (time.process_time_ns()-c0)/1e6,
                    'wall_ms': (time.perf_counter_ns()-t0)/1e6, 'memory': memory()}
        print(json.dumps(response, allow_nan=False), flush=True)
    except Exception as exc:
        print(json.dumps({'error': str(exc)}), flush=True)
