"""Export source matrices and numerical qualification; compute hosts only."""
import argparse, gzip, hashlib, io, json, os, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.sparse.csgraph import connected_components
from sim.n16b import driver as d


def digest(P):
    return hashlib.sha256(np.asarray(P,dtype='<f8').tobytes()).hexdigest()


def record(source, identity, P, **metadata):
    P=np.array(P,dtype=float);n=len(P)
    assert P.shape==(n,n) and np.isfinite(P).all()
    assert np.max(abs(P+P.T-1))<1e-12 and np.all((P>=0)&(P<=1))
    _,labels=connected_components(P>.5+1e-8,directed=True,connection='strong')
    cycle=any(np.sum(labels==k)>1 for k in set(labels))
    return dict(source=source,identity=str(identity),P=P.tolist(),matrix_sha256=digest(P),cycle=bool(cycle),
                interior=bool(np.all((P>0)&(P<1))),**metadata)


def fetch(uri):
    import fsspec
    with fsspec.open(uri,'rb') as f:return f.read()


def judges(out):
    manifest=json.loads(Path('sim/n16g/audit_manifest.json').read_text())
    def one(s):
        uri=s['store'].rstrip('/')+'/keep/run/matrices.jsonl'
        raw=fetch(uri);records=[json.loads(l) for l in raw.splitlines() if l.strip()]
        assert len(records)==s['count'],s['run']
        output=[]
        for r in records:
            output.append(record('n16g',f"{s['judge']}|{s['mode']}|{s['dataset']}|{r['id']}",r['matrices']['logit_average'],
                source_run=s['run'],judge=s['judge'],mode=s['mode'],dataset=s['dataset'],item_id=r['id'],models=r['models'],
                source_sha256=hashlib.sha256(raw).hexdigest()))
        return output
    rows=[]
    with ThreadPoolExecutor(12) as pool:
        for i,rr in enumerate(pool.map(one,manifest['sources'])):
            rows+=rr;d.progress(out,(i+1)/len(manifest['sources']),source_arms=i+1,matrices=len(rows))
    assert len({r['identity'] for r in rows})==len(rows)
    return rows


def snapshots(out):
    from sim.n16b.check import run
    run()
    for script in ['sim/check.py','sim/check2.py']:
        with (out/(Path(script).stem+'.log')).open('w') as f:
            subprocess.run([sys.executable,script],stdout=f,stderr=subprocess.STDOUT,check=True)
    rows=[]
    for r in json.loads(Path('sim/n16b/data/sources.json').read_text()):
        rows.append(record('n16b',f"{r['judge']}|{r['id']}",r['matrices']['logit_average'],source_run=r['source_run'],models=r['models']))
    from sim.n16c import core
    items,sha=core.load()
    for mode in ['all','mt','q35']:
        for rank,c in enumerate(core.candidates(items,mode)):
            rows.append(record('n16c',f"{mode}|{rank}",c['P'],source_run='+'.join(c['runs']),models=c['models'],mode=mode,rank=rank,source_sha256=sha))
    for i,r in enumerate(json.loads(Path('real/n17b_data/dynamics-unique-sources.json').read_text())):
        rows.append(record('n17b',str(i),r['matrices']['logit_average'],source_run=r['source_run'],models=r['models'],matrix_index=i,
                           raw_matrix_sha256=r.get('raw_matrix_sha256'),interiorization_epsilon=r.get('interiorization_epsilon')))
    return rows


def arena(out):
    from google.cloud import storage
    sources=json.loads(Path('sim/n23/arena_sources.json').read_text())
    rows=[]
    client=storage.Client()
    for s in sources:
        bucket,prefix=s['store'][5:].split('/',1)
        blobs=[b for b in client.list_blobs(bucket,prefix=prefix+'/keep/run/') if b.name.endswith('.npz') and '/P_' in b.name]
        if len(blobs)==1:
            raw=blobs[0].download_as_bytes();a=np.load(io.BytesIO(raw),allow_pickle=False)
            rows.append(record('n11',s['matrix'],a['P'],source_run=s['run'],models=a['models'].tolist(),source_sha256=hashlib.sha256(raw).hexdigest()))
        else:
            from sim.r3 import run_r3 as R
            models,P,N,info=R.get_matrix(s['matrix'],'140k')
            if s.get('n09_hash') and info['n09_hash']!=s['n09_hash']:raise RuntimeError('Reconstructed Arena hash differs from parent')
            rows.append(record('n11',s['matrix'],P,source_run=s['run'],models=models,reconstructed=True,parent_hash=info['n09_hash']))
    return rows


def rapidata(out):
    from sim.n19 import rapidata as r
    rows=[]
    for view in os.environ.get('N23_RAPIDATA_VIEWS','style,coherence,alignment,criteria').split(','):
        models,prompts,per,n=r.build_view(view,out)
        mats=r.dyn_matrices(view,per,prompts)
        for p in prompts:
            rows.append(record('n19',f'{view}|{p}',mats[p]['full'][0],source_run='hf:Rapidata',models=models,view=view,prompt=p))
    return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',choices=['judges','snapshots','arena','rapidata'],required=True);a=ap.parse_args()
    start=time.monotonic();out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    rows=globals()[a.source](out)
    if not rows:raise RuntimeError('No source matrices')
    with gzip.open(out/'matrices.json.gz','wt') as f:json.dump(rows,f,allow_nan=False)
    metrics=dict(source_matrices=len(rows),cyclic_matrices=sum(r['cycle'] for r in rows),noninterior_matrices=sum(not r['interior'] for r in rows),
                 control_pass=int(a.source=='snapshots'),pooled_resolved_only_agreement=None)
    d.write(out/'inventory.json',dict(metrics=metrics,source=a.source,identities=[{k:v for k,v in r.items() if k!='P'} for r in rows]))
    d.write(out/'result.json',dict(metrics=metrics,state={k:None for k in ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa']},cost=(time.monotonic()-start)/3600,tracking_url=''))
    d.progress(out,1,**metrics)
if __name__=='__main__':main()
