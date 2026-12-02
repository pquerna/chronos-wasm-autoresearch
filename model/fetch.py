#!/usr/bin/env python3
"""Fetch and verify the immutable upstream model snapshot."""
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / 'model/lock.json').read_text())
MODEL = ROOT / '.cache/checkpoint'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify():
    for name, want in LOCK['files'].items():
        path = MODEL / name
        if not path.is_file() or sha256(path) != want:
            raise ValueError(f'{path}: missing or bad checksum; run python3 model/fetch.py')


def fetch():
    MODEL.mkdir(parents=True, exist_ok=True)
    for name, want in LOCK['files'].items():
        path = MODEL / name
        if path.exists() and sha256(path) == want:
            continue
        tmp = path.with_suffix('.part')
        url = f"https://huggingface.co/{LOCK['repo']}/resolve/{LOCK['revision']}/{name}"
        try:
            with urllib.request.urlopen(url, timeout=120) as src, tmp.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            if sha256(tmp) != want:
                raise ValueError(f'{name}: bad checksum')
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    fetch()
