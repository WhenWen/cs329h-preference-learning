"""Snapshot contract: program-reviewed sources may use any absolute JSON path."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pass93
from program_scores94 import corrected


class SnapshotSources(unittest.TestCase):
    def snapshot(self, base, in_shared=False):
        records, shared, code = (base / name for name in ('records', 'shared', 'code'))
        records.mkdir()
        (shared / 'results/rolling/check').mkdir(parents=True)
        inputs = code / 'inputs'
        inputs.mkdir(parents=True)
        source = (shared / 'results/counts.json' if in_shared else
                  records / 'jobs/j0387/counts.json')
        source.parent.mkdir(parents=True, exist_ok=True)
        payload = b'{"count":3555,"total":61509}\n'
        source.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        question = dict(id='p17b1', metric='share', op='>=', value=0.1)
        row = dict(question, node='n17b', held=False, measured=3555/61509,
                   score_source=dict(kind='cell_counts', path=str(source), sha256=digest,
                                     evidence_run='r9217', unit='prompts'))
        for name, value in {'state.json': {'nodes': {}}, 'plan.json': {'nodes': []},
                            'scores.json': {}}.items():
            (records / name).write_text(json.dumps(value))
        for name in ('theory.md', 'rules.md'):
            (records / name).write_text('fixture')
        original = json.dumps(row) + '\n'
        (records / 'predictions.jsonl').write_text(original)
        (code / 'blocks93.json').write_text('{"blocks":[]}')
        (inputs / 'manifest.json').write_text('{"blocks":[],"ledger_last_id":"r9217"}')
        modules = {'refresh_sources93': SimpleNamespace(refresh=lambda *args: None),
                   'qualifications94': SimpleNamespace(snapshot=lambda *args: None)}
        args = ['pass93.py', '--records', str(records), '--shared', str(shared), '--pass-name', 'check']
        with patch.object(pass93, 'ROOT', code), patch.object(pass93.subprocess, 'run'), \
             patch.object(pass93.sys, 'argv', args), patch.dict('sys.modules', modules):
            pass93.main()
        self.assertEqual((inputs / 'rescore/program-sources' / digest).read_bytes(), payload)
        self.assertEqual((inputs / 'n93/scored_predictions.jsonl').read_text(), original)
        self.assertEqual((records / 'predictions.jsonl').read_text(), original)
        result = corrected(row, question, inputs / 'rescore')
        self.assertFalse(result['details']['program_held'])
        self.assertEqual(result['details']['score_source']['path'], str(source))
        # Location flexibility must not weaken the remote integrity check.
        (inputs / 'rescore/program-sources' / digest).write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Missing or changed'):
            corrected(row, question, inputs / 'rescore')

    def test_campaign_job_source_preserves_hash_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.snapshot(Path(tmp))

    def test_existing_shared_source_still_works(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.snapshot(Path(tmp), in_shared=True)


if __name__ == '__main__':
    unittest.main()
