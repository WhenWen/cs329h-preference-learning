"""Explicit owner qualifications; absent evidence can never discharge a hold."""
import hashlib
import json
import shutil

REQUIRED = ('mt_bench_crossfit', 'r7_crossfit', 'tie_null_variants')


def snapshot(shared, dest):
    dest.mkdir(parents=True, exist_ok=True)
    source = shared/'results/sections/assembly-qualifications.json'
    # The owner manifest supplies hashes; snapshotting itself is file I/O only.
    data = json.loads(source.read_text()) if source.exists() else {}
    for key in REQUIRED:
        for i, entry in enumerate(data.get(key, {}).get('evidence', [])):
            from pathlib import Path
            f = Path(entry['path']).resolve()
            if not f.is_relative_to((shared/'results').resolve()):
                raise ValueError('Qualification source outside shared/results')
            name = f'{key}-{i}'
            shutil.copyfile(f, dest/name)
            entry['archive'] = name
    (dest/'manifest.json').write_text(json.dumps(data, indent=1))


def blockers(source):
    p = source/'manifest.json'
    data = json.loads(p.read_text()) if p.exists() else {}
    missing = []
    for key in REQUIRED:
        q = data.get(key, {})
        good = q.get('status') == 'final' and bool(q.get('explanation')) and bool(q.get('evidence'))
        for entry in q.get('evidence', []):
            f = source/entry['archive']
            good = good and f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest() == entry.get('sha256')
        if not good:
            missing.append('real-data reporting qualification pending: '+key)
    return missing
