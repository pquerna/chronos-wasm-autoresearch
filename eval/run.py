#!/usr/bin/env python3
"""Offline P0 evaluation using pinned workerd, one process and loopback only."""
import argparse
import concurrent.futures
import contextlib
import http.client
import json
import os
import platform
import random
import socket
import statistics
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from quality import evaluate, percentile, valid_forecast
from workloads import ROOT, LOCK_PATH, QUANTILES, digest, perf_inputs

MIB = 1024 ** 2
# Engineered proxy only: linear memory includes the Rust stack, model and
# activations; reserve another 4 MiB for bounded JS/I/O and module overhead.
# Linux RSS is collected separately, not equated to Worker isolate memory.
NONLINEAR_RESERVE = 4 * MIB
LIMIT = 110 * MIB
WORKERD = ROOT / 'node_modules/.bin/workerd'


def status(pid):
    keys = {'VmRSS', 'VmHWM', 'RssAnon', 'RssFile', 'Threads'}
    return {k: int(v.split()[0]) * (1 if k == 'Threads' else 1024)
            for line in Path(f'/proc/{pid}/status').read_text().splitlines()
            for k, _, v in [line.partition(':')] if k in keys}


def runtime_ns(pid):
    # Scheduler run time at nanosecond resolution, including workerd's V8
    # background threads. The Node/Python driver is not in this process.
    total = 0
    for task in Path(f'/proc/{pid}/task').iterdir():
        try:
            total += int((task / 'schedstat').read_text().split()[0])
        except FileNotFoundError:
            pass
    return total


def get_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class Server:
    def __init__(self, proc, port):
        self.proc = proc
        self.port = port
        self.linear_peak = 0

    def http(self, method, path, data=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=30)
        try:
            headers = {'Content-Type': 'application/json'} if data is not None else {}
            conn.request(method, path, body=data, headers=headers)
            res = conn.getresponse()
            return res.status, res.headers, res.read()
        finally:
            conn.close()

    def forecast(self, case, measure=False):
        body = json.dumps({'history': case['history'], 'horizon': case['horizon']}, allow_nan=False).encode()
        before_cpu = runtime_ns(self.proc.pid) if measure else 0
        before = time.perf_counter_ns()
        code, headers, data = self.http('POST', '/forecast', body)
        wall = (time.perf_counter_ns() - before) / 1e6
        cpu = (runtime_ns(self.proc.pid) - before_cpu) / 1e6 if measure else None
        if code != 200:
            raise RuntimeError(f"{case['id']}: HTTP {code}: {data[:500]!r}")
        self.linear_peak = max(self.linear_peak, int(headers['x-chronos-linear-bytes']))
        payload = json.loads(data)
        if tuple(payload.get('quantiles', ())) != QUANTILES or not valid_forecast(payload.get('values'), case['horizon']):
            raise RuntimeError(f"{case['id']}: invalid forecast contract")
        if measure and cpu <= 0:
            raise RuntimeError('No usable positive process CPU measurement from /proc/*/schedstat')
        return payload['values'], cpu, wall


@contextlib.contextmanager
def serve(cpu, log):
    port = get_port()
    with log.open('wb') as file:
        proc = subprocess.Popen(['taskset', '-c', str(cpu), str(WORKERD), 'serve', 'workerd.capnp',
                                 '--socket-addr', f'http=127.0.0.1:{port}'], cwd=ROOT, stdout=file, stderr=file)
        server = Server(proc, port)
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    code, _, _ = server.http('GET', '/health')
                    if code == 200:
                        break
                except OSError:
                    time.sleep(.025)
            else:
                raise RuntimeError(f'workerd did not start; see {log}')
            yield server
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def run_contract_checks(server):
    def check(status_code, body):
        code, _, _ = server.http('POST', '/forecast', body)
        if code != status_code:
            raise RuntimeError(f'Expected HTTP {status_code}, got {code} for {body[:80]!r}')
    for history, horizon, extra in [([1] * 15, 1, {}), ([1] * 513, 1, {}), ([1] * 16, 0, {}),
                                    ([1] * 16, 65, {}), ([1] * 16, 2.5, {}), ([None] * 16, 1, {}),
                                    (['1'] * 16, 1, {}), ([1e300] * 16, 1, {}), ([1] * 16, 1, {'covariates': []})]:
        check(400, json.dumps(dict(history=history, horizon=horizon, **extra)).encode())
    check(400, b'{')
    check(413, b' ' * (16 * 1024 + 1))
    if server.http('GET', '/forecast')[0] != 405 or server.http('GET', '/unknown')[0] != 404:
        raise RuntimeError('Unexpected route or method status')


def reference(split):
    path = ROOT / f'.cache/reference/{split}.json'
    expected = json.loads((ROOT / 'eval/reference-lock.json').read_text())[split]
    if not path.exists():
        raise FileNotFoundError(f'Generate the pinned corpus with .cache/venv/bin/python eval/reference.py {split}')
    if digest(path) != expected:
        raise ValueError(f'Reference digest mismatch: {path}; do not rebaseline to accept a candidate')
    data = json.loads(path.read_text())
    if data['corpus_sha256'] != digest(LOCK_PATH) or data['generator_sha256'] != digest(ROOT / 'eval/workloads.py'):
        raise ValueError('Reference generated against different workload sources')
    return expected, data['cases']


def benchmark_inputs(cases):
    observed = [case for case in cases if 'actual' in case]
    for i, sample in enumerate(perf_inputs()):
        yield sample
        if i % 2 == 1:
            n = len(sample['history'])
            eligible = [case for case in observed if len(case['history']) >= n]
            if not eligible:
                raise ValueError(f'Missing observed input of length {n}')
            src = eligible[(i // 2) % len(eligible)]
            yield {'id': f'{n}x{sample["horizon"]}/observed', 'history': src['history'][-n:], 'horizon': sample['horizon']}


def timed(server, workload):
    for case in workload[::13]:
        server.forecast(case)
    stats = {item['id']: {'cpu_ms': [], 'wall_ms': []} for item in workload}
    indices = list(range(len(workload)))
    rnd = random.Random(2601201)
    for _ in range(3):
        rnd.shuffle(indices)
        for idx in indices:
            item = workload[idx]
            _, cpu, wall = server.forecast(item, measure=True)
            stats[item['id']]['cpu_ms'].append(cpu)
            stats[item['id']]['wall_ms'].append(wall)
    cpu = statistics.mean(statistics.median(sample['cpu_ms']) for sample in stats.values())
    tail = percentile([t for record in stats.values() for t in record['wall_ms']], .95)
    return {'weighted_forecast_cpu_ms': cpu, 'warm_wall_p95_ms': tail, 'samples': stats}


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('development', 'validation'), default='development')
    parser.add_argument('--quality-only', action='store_true')
    parser.add_argument('--cpu', type=int, default=os.environ.get('CHRONOS_BENCH_CPU'))
    args = parser.parse_args()
    if args.split == 'validation' and not args.quality_only:
        parser.error('validation is for quality promotion, not speed optimization')
    cores = sorted(os.sched_getaffinity(0))
    cpu = args.cpu if args.cpu is not None else cores[0]
    if cpu not in cores:
        parser.error(f'CPU {cpu} is outside current affinity: {cores}')
    run = f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}'
    output = ROOT / '.cache/receipts' / run
    output.mkdir(parents=True)
    receipt = dict(run=run, revision=command('git', 'rev-parse', 'HEAD'), diff=command('git', 'status', '--porcelain'),
                   split=args.split, host=platform.uname()._asdict(), cpu=cpu,
                   cpu_model=next((line.partition(':')[2].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                                   if line.startswith('model name')), None),
                   quality=None, performance=None, memory=None, cold=None, repeat=None, acceptance='not_evaluated')
    try:
        receipt['runtime'] = command(str(WORKERD), '--version')
        receipt['compiler'] = command('rustc', '-Vv')
        wasm = ROOT / 'worker/generated/engine.wasm'
        artifact = json.loads((ROOT / 'worker/generated/artifact.json').read_text())
        receipt['artifact'] = artifact | {'wasm_bytes': wasm.stat().st_size, 'wasm_sha256': digest(wasm)}
        receipt['reference_sha256'], cases = reference(args.split)
        receipt['benchmark_source_sha256'] = {p: digest(ROOT / p) for p in ('eval/run.py', 'eval/quality.py', 'workerd.capnp')}
        with serve(cpu, output / 'workerd.log') as server:
            run_contract_checks(server)
            idle = status(server.proc.pid)
            known = cases[0]
            first, cold_cpu, cold_wall = server.forecast(known, measure=True)
            receipt['cold'] = {'cpu_ms': cold_cpu, 'wall_ms': cold_wall, 'includes_first_forecast': True}
            forecasts = {c['id']: server.forecast(c)[0] for c in cases}
            receipt['quality'] = quality = evaluate(cases, forecasts)
            if quality['passed'] and not args.quality_only:
                receipt['performance'] = timed(server, list(benchmark_inputs(cases)))
            if first != server.forecast(known)[0]:
                raise RuntimeError('Warm repeated request changed the forecast')
            receipt['memory'] = {'proc_idle': idle, 'proc_final': status(server.proc.pid),
                                 'wasm_linear_peak_bytes': server.linear_peak,
                                 'engineered_peak_bytes': server.linear_peak + NONLINEAR_RESERVE}
        # First requests from concurrent clients also exercise shared loading.
        # Compare their actual result arrays with the sequential forecasts.
        with serve(cpu, output / 'workerd-concurrent.log') as concurrent_server:
            subset = [cases[0], cases[len(cases) // 2], cases[-1]]
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(subset)) as pool:
                results = list(pool.map(concurrent_server.forecast, subset))
            if any(result[0] != forecasts[c['id']] for c, result in zip(subset, results)):
                raise RuntimeError('Concurrent cold request changed a forecast')
            receipt['repeat'] = {'repeat_forecast_exact': True, 'concurrent_cold_requests': len(results),
                                 'concurrent_wall_ms': [r[2] for r in results]}
        if receipt['memory']['engineered_peak_bytes'] >= LIMIT:
            raise RuntimeError('Failed the <110 MiB local engineered-memory gate')
        if not quality['passed']:
            raise RuntimeError('; '.join(quality['failures']))
        receipt['acceptance'] = 'passed_local_gates'
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        receipt['acceptance'] = 'failed_local_gates'
        receipt['error'] = str(exc)
        print(f'FAIL: {exc}', file=sys.stderr)
    finally:
        report = output / 'result.json'
        report.write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
        print(f'Receipt: {report.relative_to(ROOT)}')
    if receipt['acceptance'] != 'passed_local_gates':
        return 1
    print(f"Quality passed ({len(cases)} cases); engineered memory {receipt['memory']['engineered_peak_bytes'] / MIB:.2f} MiB")
    if receipt['performance']:
        perf = receipt['performance']
        print(f"METRIC weighted_forecast_cpu_ms={perf['weighted_forecast_cpu_ms']:.6f}")
        print(f"METRIC warm_wall_p95_ms={perf['warm_wall_p95_ms']:.6f}")
    print(f"METRIC engineered_peak_mib={receipt['memory']['engineered_peak_bytes'] / MIB:.3f}")
    print(f"METRIC cold_wall_ms={receipt['cold']['wall_ms']:.3f}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
