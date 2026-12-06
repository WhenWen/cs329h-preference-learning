"""Remote regression for watcher event coverage, without submitting jobs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from watch93 import signature, FOCUS

def main():
    assert 'n19b' in FOCUS
    with TemporaryDirectory() as tmp:
        root=Path(tmp);records=root/'records';shared=root/'shared'
        records.mkdir();(shared/'results/sections').mkdir(parents=True)
        (records/'ledger.jsonl').write_text('')
        (records/'state.json').write_text('{"nodes":{}}')
        for name in ('predictions.jsonl','scores.json'):
            (records/name).write_text('{}')
        before=signature(records,shared)
        (records/'scores.json').write_text('{}')
        assert signature(records,shared)==before, 'rewritten identical score file must not trigger jobs'
        (records/'scores.json').write_text('{"n":13}')
        changed=signature(records,shared)
        assert changed!=before
        (records/'ledger.jsonl').write_text(json.dumps(dict(id='r1',node='n19b',arm='crossover',status='done'))+'\n')
        assert signature(records,shared)!=changed
    print('n94 watcher source changes and n19b events passed')

if __name__=='__main__':main()
