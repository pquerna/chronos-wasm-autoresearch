"""Versioned evaluation inputs; do not revise to favor an implementation."""
import csv
import hashlib
import heapq
import json
import math
import random
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / 'eval/corpus-lock.json'
LOCK = json.loads(LOCK_PATH.read_text())
CONTEXTS = (16, 32, 64, 128, 256, 512)
HORIZONS = (1, 7, 14, 30, 64)
QUANTILES = (0.1, 0.5, 0.9)


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def m4_inputs(split):
    cache = ROOT / '.cache/m4'
    cache.mkdir(parents=True, exist_ok=True)
    for frequency, metadata in LOCK['m4'].items():
        paths = {}
        for part in ('train', 'test'):
            name = f'{frequency}-{part}.csv'
            path = paths[part] = cache / name
            if path.exists() and digest(path) == metadata[part]:
                continue
            url = f"https://raw.githubusercontent.com/Mcompetitions/M4-methods/{LOCK['m4Commit']}/Dataset/{part.title()}/{name}"
            tmp = path.with_suffix('.part')
            try:
                with urllib.request.urlopen(url, timeout=120) as src, tmp.open('wb') as dst:
                    shutil.copyfileobj(src, dst)
                if digest(tmp) != metadata[part]:
                    raise ValueError(f'{name}: dataset checksum mismatch')
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)

        def ranked(key):
            return hashlib.sha256(f'chronos-p0-v1/{key}'.encode()).digest()

        with paths['test'].open(newline='') as src:
            rows = csv.reader(src)
            next(rows)
            limit = 12 if split == 'development' else 24
            # Completely disjoint source IDs selected by hash, not by the
            # reference's or candidate's measured performance.
            choices = heapq.nsmallest(limit * 4,
                (row for row in rows if ranked(row[0])[0] % 2 == (split == 'validation')),
                key=lambda row: ranked(row[0]))
            futures = {key: tuple(map(float, values)) for key, *values in choices}
        series = {}
        with paths['train'].open(newline='') as src:
            rows = csv.reader(src)
            next(rows)
            for row in rows:
                key, *values = row
                if key not in futures:
                    continue
                while values and values[-1] in ('', 'NA'):
                    values.pop()
                length = (32, 64, 127, 256, 511, 512)[ranked(key)[1] % 6]
                try:
                    series[key] = [float(v) for v in values[-length:]]
                except ValueError:
                    continue
        viable = [key for key, *_ in choices if key in series and len(series[key]) >= 16 and
                  all(map(math.isfinite, (*series[key], *futures[key]))) and 1 <= len(futures[key]) <= 64]
        if len(viable) < limit:
            raise ValueError(f'M4 {frequency}: not enough contract-compatible series')
        for key in viable[:limit]:
            yield {'id': f'm4-{key}', 'category': f'M4-{frequency}', 'history': series[key],
                   'horizon': len(futures[key]), 'actual': futures[key], 'lag': metadata['lag']}


def signal(kind, n, salt):
    rnd = random.Random(salt)
    if kind == 'constant': return [12.0] * n
    if kind == 'zero': return [0.0] * n
    if kind == 'tiny': return [1e-12 * (math.sin(i / 3) + .1 * rnd.uniform(-1, 1)) for i in range(n)]
    if kind == 'huge': return [1e16 * (2 + math.sin(i / 3)) for i in range(n)]
    if kind == 'negative': return [-10 - i * .1 for i in range(n)]
    if kind == 'step': return [rnd.uniform(-1, 1) + (15 if i > n // 2 else 0) for i in range(n)]
    if kind == 'trend': return [i * .25 + rnd.uniform(-.25, .25) for i in range(n)]
    if kind == 'seasonal': return [5 + 2 * math.sin(i * math.tau / 7) + math.cos(i * math.tau / 24) for i in range(n)]
    if kind == 'outlier': return [.07 * i + (1000 if i == n * 2 // 3 else 0) for i in range(n)]
    if kind == 'intermittent': return [rnd.randint(1, 30) if rnd.random() < .13 else 0 for _ in range(n)]
    if kind == 'noise': return [rnd.gauss(0, 3) for _ in range(n)]
    if kind == 'low-variance': return [1 + 1e-5 * rnd.uniform(-1, 1) for _ in range(n)]
    if kind == 'scale-shift': return [rnd.gauss(0, 1 if i < n * 3 // 4 else 100) for i in range(n)]
    raise ValueError(kind)


FAMILIES = ('constant', 'zero', 'tiny', 'huge', 'negative', 'step', 'trend', 'seasonal',
            'outlier', 'intermittent', 'noise', 'low-variance', 'scale-shift')


def synthetic(split):
    sizes = (16, 17, 31, 47, 63, 95, 128, 192, 255, 256, 383, 511, 512)
    if split == 'validation':
        sizes = tuple(reversed(sizes))
    for i, (kind, length) in enumerate(zip(FAMILIES, sizes)):
        horizon = (1, 7, 14, 16, 17, 30, 32, 33, 47, 48, 49, 63, 64)[i]
        yield {'id': f'synthetic-{kind}-{split}', 'category': f'synthetic-{kind}', 'horizon': horizon,
               'history': signal(kind, length, 61202 if split == 'validation' else 60101)}


def quality_inputs(split):
    return [*m4_inputs(split), *synthetic(split)]


def perf_inputs():
    for i, n in enumerate(CONTEXTS):
        for j, h in enumerate(HORIZONS):
            # Every shape gets a mix of two non-identical inputs so an
            # input-specific fast path or inter-request prediction cache is
            # not rewarded. All shape cells have equal weight.
            for k in range(2):
                kind = ('seasonal', 'intermittent', 'noise', 'trend', 'step', 'outlier')[(i + j + k) % 6]
                yield {'id': f'{n}x{h}/{k}', 'horizon': h, 'history': signal(kind, n, 2000 + 100*i + 10*j + k)}
