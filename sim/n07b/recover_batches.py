"""Replace exactly the failed batches; reuse other saved result bytes, never checkpoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def stage_rows(rows, retries, out, runid):
    """Validate the full source batch set before writing any reusable results."""
    indexed={}
    for name,raw in rows:
        row=json.loads(raw);key=(row['cell_id'],row['B'])
        if key in indexed:raise ValueError('duplicate source batch')
        indexed[key]=(name,raw,row)
    failed={key for key,(_,_,r) in indexed.items() if not r['replay'].get('passed',False)}
    if failed!=retries:raise ValueError(f'failed batch selection differs: {failed} != {retries}')
    cells={cid for cid,_ in indexed}
    if set(indexed)!={(cid,B) for cid in cells for B in (256,1024,4096,16384)}:
        raise ValueError('source batch set is incomplete')
    receipts=[]
    for (cid,B),(name,raw,row) in indexed.items():
        if (cid,B) in retries:continue
        dest=out/'shared/results/07b'/f'{runid}-{cid}-B{B}.json'
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
        receipts.append({'cell_id':cid,'B':B,'source':name,'destination':str(dest.relative_to(out)),
                         'sha256':hashlib.sha256(raw).hexdigest()})
    return receipts


def runtime_key(runtime):
    keys=('python','numpy','scipy','numba','llvm','cpu','features','libc','environment')
    result={k:runtime[k] for k in keys}
    result['blas']=[{k:b.get(k) for k in ('internal_api','version','threading_layer','architecture','num_threads')} for b in runtime['blas']]
    result['blas']=sorted(result['blas'],key=lambda b:json.dumps(b,sort_keys=True))
    return json.loads(json.dumps(result))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source-run',required=True)
    ap.add_argument('--qualification',required=True,help='GCS runtime-probe artifact with passing selected references')
    ap.add_argument('--retry',required=True,action='append',help='cell_id:B')
    args,remaining=ap.parse_known_args()
    if os.environ.get('LOOP_CHECKPOINTS_OF'):raise RuntimeError('recovery must use a fresh arm store')
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    # A reattempt may restore only checkpoints created by THIS fresh arm and runtime.
    from google.cloud import storage
    from sim.n07b import run as production
    from sim.n07b.runtime_probe import fingerprint
    bucket=storage.Client().bucket('marin-us-central1')
    prefix=f'kaiyuew/research-loop/rloop-73aae347-{args.source_run}/shared/results/07b/'
    qbucket,_,qkey=args.qualification[5:].partition('/')
    if not args.qualification.startswith('gs://'):raise ValueError('qualification must be a GCS artifact')
    qualification=json.loads(storage.Client().bucket(qbucket).blob(qkey).download_as_bytes())
    runtime=fingerprint()
    if runtime_key(runtime)!=runtime_key(qualification['runtime']):raise RuntimeError('runtime differs from qualified replay host')
    rows=[(b.name,b.download_as_bytes()) for b in bucket.list_blobs(prefix=prefix)
          if b.name.endswith('.json') and '-B' in b.name]
    retries={(s.split(':')[0],int(s.split(':')[1])) for s in args.retry}
    qualified={(r['cell_id'],r['B']) for r in qualification['rows'] if r['passed'] and r['original_chunked_equal'] and r['final_rng_equal']}
    if not retries<=qualified:raise RuntimeError('selected retries have not passed qualification')
    receipts=stage_rows(rows,retries,out,os.environ['LOOP_RUN_ID'])
    store=production.Store(out)
    for rec in receipts:store.put(out/rec['destination'])
    provpath=Path('shared/results/07b')/f'{os.environ["LOOP_RUN_ID"]}-recovery.json'
    previous=store.restore(provpath)
    if previous.exists() and runtime_key(json.loads(previous.read_text())['runtime'])!=runtime_key(runtime):
        raise RuntimeError('refusing checkpoint resume in changed numerical environment')
    provenance={'source_run':args.source_run,'retries':sorted(retries),'reused':receipts,
                'runtime':runtime,'qualification':args.qualification,'checkpoint_policy':'No source checkpoint imported; only successful batch results reused byte for byte.'}
    dest=out/'shared/results/07b'/f'{os.environ["LOOP_RUN_ID"]}-recovery.json'
    dest.write_text(json.dumps(provenance,indent=2));store.put(dest)
    # Parent workers can only simulate selected failed batches. Any lost cache is a hard error.
    original=production.simulate_batch
    # Top-level name required by the process-pool pickler; Linux fork preserves original.
    global _original,_retries
    _original=original;_retries=retries
    production.simulate_batch=guarded_simulate
    sys.argv=[sys.argv[0],*remaining]
    production.main()


def guarded_simulate(entry,B,out,smoke=False):
    key=(entry['cell_id'],B)
    if key not in _retries:
        p=out/'shared/results/07b'/f'{os.environ["LOOP_RUN_ID"]}-{key[0]}-B{B}.json'
        if not p.exists():raise RuntimeError('missing reusable result; refusing to resample unaffected batch')
        return json.loads(p.read_text())
    return _original(entry,B,out,smoke)

if __name__=='__main__':main()
