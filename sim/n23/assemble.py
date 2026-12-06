"""Freeze exact matrices and reuse cell identities before production; CPU only."""
import argparse,gzip,json,os,shlex,time,csv,io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sim.n16b import driver as d
from sim.n23.prepare import fetch,digest
from sim.n23.dynamics import TAUS

BASE='gs://marin-us-central1/kaiyuew/research-loop/rloop-73aae347-'

def lines(run,name):
    raw=fetch(BASE+run+'/keep/run/'+name)
    if name.endswith('.gz'):raw=gzip.decompress(raw)
    return [json.loads(l) for l in raw.splitlines() if l.strip()]


def cellkey(r):
    if r.get('kind')!='flow' or r.get('lam') not in (0.,.25,.5,.75,1.):return None
    ti=next((i for i,t in enumerate(TAUS) if abs(r['tau']-t)<1e-14),None)
    if ti is None:return None
    ai=int(np.argmin(abs(d.ALPHAS-r['alpha'])))
    if abs(d.ALPHAS[ai]-r['alpha'])>1e-9*max(1,r['alpha']):raise RuntimeError('Unknown speed')
    return f"{ti}|{float(r['lam'])}|{ai}|{r['start']}|flow"


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');args=ap.parse_args()
    started=time.monotonic();out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True,parents=True)
    data=Path('sim/n23/data');inputs=[]
    for path in sorted(data.glob('r*.json.gz')):
        with gzip.open(path,'rt') as f:inputs+=json.load(f)
    if not args.partial and set(r['source'] for r in inputs)!={'n16b','n16c','n16g','n17b','n11','n19'}:raise RuntimeError('Missing source family')
    matrices=[];byhash={};aliases={};oldindex={};counter=0
    for r in inputs:
        if r['source']=='n16b':oldindex[counter]=r['matrix_sha256'];counter+=1
        aliases[(r['source'],r['identity'])]=r['matrix_sha256']
        if not r['cycle']:continue
        if not r['interior']:raise RuntimeError('Source requires boundary qualification')
        h=r['matrix_sha256']
        if h not in byhash:
            rec=dict(r,reuse={},sources=[],aliases=[]);matrices.append(rec);byhash[h]=rec
        rec=byhash[h]
        if r['source'] not in rec['sources']:rec['sources'].append(r['source'])
        rec['aliases'].append(dict(source=r['source'],identity=r['identity'],source_run=r['source_run']))
    count={};seen=0
    def accept(r,h,source):
        nonlocal seen
        key=cellkey(r)
        if key is None or h not in byhash:return
        # Preserve actual valid trajectories. Unresolved/finite-tail-only labels require extension.
        if not r.get('resolved') or r.get('label') not in ('converged','local_growth'):return
        q=dict(r,reuse_source=source,reused=True)
        q={k:v for k,v in q.items() if k not in ('trace','checkpoints')}
        old=byhash[h]['reuse'].get(key)
        if old and (old.get('label'),old.get('theory'))!=(q.get('label'),q.get('theory')):
            raise RuntimeError(f'Conflicting valid reused labels {h} {key}')
        byhash[h]['reuse'][key]=q;count[source]=count.get(source,0)+1;seen+=1
    for r in lines('r6572','joined-cells.jsonl.gz'):accept(r,oldindex[r['matrix']],'n16b:r6572')
    d.progress(out,.2,reused_rows=seen)
    # R6: original physical temperatures plus the corrected, audited diagnostic replacement.
    corrected={(r['run'],r['source_cell_index']):r for r in lines('r15418','diagnostic-cells.jsonl.gz')}
    for chunk in range(8):
        per={}
        for r in lines('r12713',f'raw-cells-{chunk}.jsonl.gz'):
            run=r['run'];i=per.get(run,0);per[run]=i+1
            original=r;r=corrected.get((run,i),r)
            h=aliases[('n17b',str(original['matrix_index']))]
            accept(r,h,'n17b:r15418')
    d.progress(out,.4,reused_rows=seen)
    parents=json.loads((data/'n16c_parents.json').read_text())
    def one(s):
        if s['flags']:raise RuntimeError(f"Flagged parent {s['id']}")
        cmd=shlex.split(s['command']);mode=cmd[cmd.index('--mode')+1] if '--mode' in cmd else 'all';rank=cmd[cmd.index('--rank')+1]
        h=aliases[('n16c',mode+'|'+rank)]
        raw=fetch(s['store']+'/keep/run/cells.jsonl')
        return h,s['id'],[json.loads(l) for l in raw.splitlines() if l.strip()]
    with ThreadPoolExecutor(16) as pool:
        for h,run,rr in pool.map(one,parents):
            for r in rr:accept(r,h,'n16c:'+run)
    # Arena starts use the same normalized RNG(0) direction as n16b.
    from google.cloud import storage
    client=storage.Client()
    for src in json.loads((data/'arena_parents.json').read_text()):
        cmd=shlex.split(src['command']);name=cmd[cmd.index('--matrix')+1]
        if name.startswith('f1:'):continue
        h=aliases[('n11',name)]
        bucket,prefix=src['store'][5:].split('/',1)
        blobs=[b for b in client.list_blobs(bucket,prefix=prefix+'/keep/run/') if '/cells_v2_' in b.name and b.name.endswith('.csv')]
        if len(blobs)!=1:raise RuntimeError('Missing Arena cells '+src['id'])
        for r in csv.DictReader(io.StringIO(blobs[0].download_as_text())):
            if r['kind']!='tt' or r['label']!='converged' or r.get('resolved') not in ('True','true','1'):continue
            q=dict(r,kind='flow',lam=1.,tau=float(r['tau']),alpha=float(r['alpha']),resolved=True,agree=r['agree'] in ('True','true','1'),theory=r['jclass'])
            for k in ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude']:
                if k in q:q[k]=float(q[k]) if q[k] else None
            accept(q,h,'n11:'+src['id'])
    # In-flight n16l averaging cells are reserved for that owner, never duplicated here.
    for m in json.loads((data/'n16h.json').read_text()):
        h=digest(m['P'])
        if h not in byhash:continue
        for ti,alpha in m['n16c_unstable_small']['1.0']:
            if ti!=8:continue  # .1 is the sole shared physical tau on the n23 grid
            ai=int(np.argmin(abs(d.ALPHAS-alpha)))
            for start in ('small','large'):
                key=f'1|1.0|{ai}|{start}|finite_average'
                byhash[h]['reuse'][key]=dict(start=start,kind='finite_average',tau=.1,lam=1.,alpha=float(d.ALPHAS[ai]),
                    label='pending_parent',resolved=False,agree=False,parent='n16l',rank=m['rank'],reused=True,
                    note='Join qualified m-observable trajectory or extend its saved state; do not rerun')
    for r in matrices:
        r['cyclic_share_kappa']=float(d.core.hodge_kappa(np.array(r['P'])))
    obj=dict(matrices=matrices,inputs=len(inputs),unique_cyclic_matrices=len(matrices),reuse_counts=count,
             unit='unique numerical matrix x physical tau x alpha x variant x start',source_runs=[p.stem for p in data.glob('r*.json.gz')])
    with gzip.open(out/'production.json.gz','wt') as f:json.dump(d.clean(obj),f,allow_nan=False)
    d.write(out/'manifest-summary.json',dict(input_matrices=len(inputs),unique_cyclic_matrices=len(matrices),reuse_counts=count,
        sources={s:sum(s in r['sources'] for r in matrices) for s in ['n16b','n16c','n16g','n11','n17b','n19']},
        identities=[dict(index=i,hash=r['matrix_sha256'],sources=r['sources'],reuse_cells=len(r['reuse'])) for i,r in enumerate(matrices)]))
    d.write(out/'result.json',dict(metrics=dict(source_qualification_pass=1,source_matrices=len(inputs),unique_cyclic_matrices=len(matrices),
        reused_cells=sum(len(r['reuse']) for r in matrices),pooled_resolved_only_agreement=None),state={},cost=(time.monotonic()-started)/3600,tracking_url=''))
    d.progress(out,1,unique_cyclic_matrices=len(matrices),reused_rows=seen)
if __name__=='__main__':main()
