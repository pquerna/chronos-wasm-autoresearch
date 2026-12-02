#!/usr/bin/env python3
"""Produce local, immutable FP32 reference receipts using the official pipeline."""
import argparse
import importlib.metadata
import json
import os
import sys

from workloads import LOCK_PATH, QUANTILES, ROOT, digest, quality_inputs

sys.path.insert(0, str(ROOT / 'model'))
from fetch import LOCK, MODEL, verify  # noqa: E402


def prepare(split):
    import torch
    from chronos import Chronos2Pipeline

    if importlib.metadata.version('chronos-forecasting') != '2.3.2' or torch.__version__ != '2.8.0+cpu':
        raise ValueError('Use the pinned reference environment')
    verify()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pipeline = Chronos2Pipeline.from_pretrained(
        MODEL, device_map='cpu', dtype=torch.float32, attn_implementation='eager', local_files_only=True,
    )
    cases = quality_inputs(split)
    for case in cases:
        tensor = torch.tensor([[case['history']]], dtype=torch.float32)
        predictions, _ = pipeline.predict_quantiles(tensor, prediction_length=case['horizon'],
                                                    batch_size=1, quantile_levels=list(QUANTILES))
        case['reference'] = predictions[0][0].tolist()
    dest = ROOT / f'.cache/reference/{split}.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {'split': split, 'upstream': LOCK, 'corpus_sha256': digest(LOCK_PATH),
               'generator_sha256': digest(ROOT / 'eval/workloads.py'),
               'requirements_sha256': digest(ROOT / 'model/reference-requirements.txt'),
               'precision': 'CPU float32, eager attention, deterministic, one thread, batch=1',
               'quantiles': QUANTILES, 'cases': cases}
    temp = dest.with_suffix('.part')
    temp.write_text(json.dumps(payload, allow_nan=False, separators=(',', ':')) + '\n')
    os.replace(temp, dest)
    print(f'{dest.relative_to(ROOT)}: {len(cases)} cases; sha256={digest(dest)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['development', 'validation', 'all'])
    split = parser.parse_args().split
    for name in ('development', 'validation') if split == 'all' else (split,):
        prepare(name)
