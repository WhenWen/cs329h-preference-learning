"""n16h shared helpers: frozen n16c matrices, JSON hygiene, progress, and a shared summary prefix for the read."""
import json
import os
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / 'data' / 'matrices.json'
TAG = 'v1'  # bump when shard outputs from an earlier version must not be read
TAUS = np.logspace(-3, 0, 13)
ALPHAS = np.logspace(-2, 4, 25)
LAMS = (1., .99, .9, .5)
ETAS = (.01, .1, 1.)


def matrices():
    return json.loads(DATA.read_text())


def clean(v):
    if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    if isinstance(v, np.ndarray): return clean(v.tolist())
    if isinstance(v, np.bool_): return bool(v)
    if isinstance(v, np.integer): return int(v)
    if isinstance(v, (np.floating, float)): return float(v) if np.isfinite(v) else None
    return v


def write(path, obj):
    Path(path).write_text(json.dumps(clean(obj), allow_nan=False))


def progress(out, fraction, **metrics):
    with (Path(out) / 'progress.jsonl').open('a') as f:
        f.write(json.dumps(clean(dict(fraction=fraction, metrics=metrics))) + '\n')


def shared_prefix():
    """Sibling prefix of this arm's own store, the same for every arm of the campaign."""
    gcs = os.environ.get('LOOP_GCS_DIR', '')
    if not gcs.startswith('gs://'): return None
    return gcs.rstrip('/').rsplit('/', 1)[0] + f'/n16h-shared/{TAG}'


def _bucket(prefix):
    from google.cloud import storage
    b, base = prefix[5:].split('/', 1)
    return storage.Client().bucket(b), base


def upload(name, obj):
    prefix = shared_prefix()
    if prefix is None: raise RuntimeError('LOOP_GCS_DIR is not a gs:// store; cannot publish shard summary')
    bucket, base = _bucket(prefix)
    bucket.blob(f'{base}/{name}').upload_from_string(json.dumps(clean(obj), allow_nan=False), content_type='application/json')
    return f'{prefix}/{name}'


def list_shared(sub):
    prefix = shared_prefix()
    bucket, base = _bucket(prefix)
    out = {}
    for blob in bucket.client.list_blobs(bucket, prefix=f'{base}/{sub}/'):
        out[blob.name.rsplit('/', 1)[1]] = json.loads(blob.download_as_bytes())
    return out


def flow_shards(per=3):
    """Deterministic flow shards: each rank's window tau indices in groups of `per`."""
    shards = []
    for m in matrices():
        w = m['window_tau_indices']
        for k in range(0, len(w), per):
            shards.append((m['rank'], w[k:k + per]))
    return shards


GAME_TAU_INDICES = (2, 4, 6, 8, 10)


def game_taus(m):
    return [t for t in GAME_TAU_INDICES if t in m['window_tau_indices']]
