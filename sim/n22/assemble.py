"""Fetch archived n22 inputs on the matching compute pool, then run the reader."""
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    import fsspec
    from sim.n22.robustness import progress
    out = Path(os.environ['LOOP_RUN_DIR'])
    root = Path('/tmp') / ('n22-inputs-' + os.environ['LOOP_RUN_ID'])
    root.mkdir(parents=True, exist_ok=True)
    for path in Path('sim/n22/review-inputs').glob('*'):
        shutil.copytree(path, root / path.name, dirs_exist_ok=True)
    manifest = json.loads(Path(os.environ.get('N22_MANIFEST', 'sim/n22/review-manifest.json')).read_text())

    def fetch(entry):
        folder = root / entry['run']
        folder.mkdir(exist_ok=True)
        fs, prefix = fsspec.core.url_to_fs(entry['store'])
        for name in entry['files']:
            remote = prefix + ('/' if name == 'result.json' else '/keep/run/') + name
            with fs.open(remote, 'rb') as src:
                (folder / name).write_bytes(src.read())
        return entry['run']

    progress(out, 0, {'phase': 'download', 'runs': len(manifest)})
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for i, run in enumerate(pool.map(fetch, manifest)):
            progress(out, .2 * (i + 1) / len(manifest), {'phase': 'download', 'run': run})
    (out / 'input-manifest.json').write_text(json.dumps(manifest, indent=2))
    import unittest
    from sim.n22 import test_robustness, test_zero_events
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m)
                               for m in (test_robustness, test_zero_events))
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise RuntimeError('Scientific controls failed')
    sys.argv = ['final', '--inputs', str(root)] + sys.argv[1:]
    from sim.n22.final import main as read
    read()


if __name__ == '__main__':
    main()
