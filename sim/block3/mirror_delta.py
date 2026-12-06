"""Local I/O-only mirror. Scientific arithmetic stays in compute-host arms.

Copies completed artifacts and their already-written report text; never fits,
integrates, eigendecomposes, or recomputes scientific metrics locally.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from google.cloud import storage

BASE=Path('/scr/kaiyue/research-loop-test/rc-probe/settings-runs/cs329h-cycles')
SHARED=Path('/scr/kaiyue/research-loop-test/prepared/cs329h-cycles/shared')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--minutes',type=float,default=90);args=ap.parse_args()
    b=storage.Client().bucket('marin-us-central1')
    raw=SHARED/'results/block3';raw.mkdir(parents=True,exist_ok=True)
    statefile=raw/'delta_mirror_state.json'
    copied=set(json.loads(statefile.read_text())) if statefile.exists() else set()
    stop=time.monotonic()+args.minutes*60
    def copy(row):
        run=row['id'];prefix='kaiyuew/research-loop/rloop-73aae347-'+run
        result=json.loads(b.blob(prefix+'/result.json').download_as_text())
        (raw/f'delta_result_{run}.json').write_text(json.dumps(result))
        for rel in result.get('artifact_files',[]):
            if not rel.startswith('shared/results/block3/'):raise ValueError(rel)
            path=SHARED/rel.removeprefix('shared/');path.parent.mkdir(parents=True,exist_ok=True)
            b.blob(prefix+'/'+rel).download_to_filename(str(path))
        is_audit='audit_delta.py' in row['command']
        stem='block3_raw_audit_' if is_audit else 'block3_extension_'
        for ext in ['png','pdf']:
            rel='shared/figures/'+stem+run+'.'+ext
            path=SHARED/rel.removeprefix('shared/');path.parent.mkdir(parents=True,exist_ok=True)
            b.blob(prefix+'/'+rel).download_to_filename(str(path))
        return run
    while time.monotonic()<stop:
        rows=[json.loads(l) for l in (BASE/'ledger.jsonl').open()]
        relevant=[r for r in rows if any(s in r.get('command','') for s in ['sim/block3/delta.py --shard','sim/block3/audit_delta.py'])]
        pending=[r for r in relevant if r['status']=='done' and r['id'] not in copied]
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures={pool.submit(copy,r):r['id'] for r in pending}
            for f,run in futures.items():
                try:copied.add(f.result());print('copied',run,flush=True)
                except Exception as e:print('mirror retry',run,repr(e),flush=True)
        statefile.write_text(json.dumps(sorted(copied)))
        originals=[r for r in rows if r.get('node')=='n03' and 'sim/block3/experiment.py' in r.get('command','') and r['status']!='done']
        index={'copied':sorted(copied),'runs':[{'id':r['id'],'status':r['status'],'command':r['command']} for r in relevant],
               'original_outstanding':[r['id'] for r in originals]}
        (raw/'delta_run_index.json').write_text(json.dumps(index,indent=2))
        text='### Block 3 C4 follow-up: partial\n\n'
        text+=f'Artifacts mirrored for {len(copied)} of {len(relevant)} submitted audit/extension arms. '
        text+='Original arms still out: '+(', '.join(index['original_outstanding']) or 'none')+'. '
        text+='The frozen selection contains 1,145 disjoint shards; two were submitted directly for qualification, the remaining 1,143 are in j0344/output.json. '
        text+='See `results/block3/delta_run_index.json` for exact outstanding arm IDs.\n\n'
        audits=[r for r in relevant if 'audit_delta.py' in r['command'] and r['id'] in copied]
        if audits:
            p=raw/f'section_{audits[-1]["id"]}.md'
            if p.exists():text+=p.read_text()
        section=SHARED/'results/sections/block3-c4-delta.md';section.parent.mkdir(parents=True,exist_ok=True);section.write_text(text)
        summary=SHARED/'results/SUMMARY.md'
        begin='<!-- BLOCK3_C4_DELTA_BEGIN -->';end='<!-- BLOCK3_C4_DELTA_END -->'
        if summary.exists():
            old=summary.read_text();new=begin+'\n'+text+'\n'+end
            if begin in old and end in old:
                head,rest=old.split(begin,1);_,tail=rest.split(end,1);new=head+new+tail
            else:new=old+'\n\n'+new+'\n'
            # A concurrent writer's changed version wins; retry on next poll.
            if summary.read_text()==old:summary.write_text(new)
        time.sleep(20)

if __name__=='__main__':main()
