"""Build the complete selection on a compute host; no stochastic simulation."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from google.cloud import storage
from scipy.special import softmax
from sim.block07.model import family, equilibrium, linearization, step_matrix
from sim.block07.run import FAMILIES, ALPHAS, Store

KEYS=('family','n','c','weight_index','tau','lam','algorithm','alpha','start','actual_b','fixed_b_sensitivity')

def key(row):
    # Hosts differ by one ULP in logspace; these are the same frozen-grid cell.
    # Preserve exact values in observations for replay, canonicalize identity only.
    return tuple(format(row[k],'.12g') if isinstance(row[k],float) else row[k] for k in KEYS)

def main():
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    store=Store(out);client=storage.Client()
    sources=json.loads(Path('sim/n07b/sources.json').read_text())
    completed=[s for s in sources if s['status']=='done' and s['metrics'].get('unique_cells')]
    assert len(completed)==108, len(completed)
    grouped={}; inventory=[]
    for si,source in enumerate(completed):
        prefix=source['state_variables']['artifact_prefix']
        bucket_name,_,prefix_key=prefix[5:].partition('/')
        blobs=list(client.list_blobs(bucket_name,prefix=prefix_key+'/shared/results/07/'+source['id']+'-cell-'))
        blobs=[b for b in blobs if b.name.endswith('.json')]
        assert len(blobs)==source['metrics']['unique_cells'], (source['id'],len(blobs))
        with ThreadPoolExecutor(max_workers=16) as pool:
            rows=list(pool.map(lambda b:json.loads(b.download_as_text()),blobs))
        for row in rows:
            assert row['run_id']==source['id'] and row['seed']==0
            k=key(row)
            entry=grouped.setdefault(k, {'parameters':{f:row[f] for f in KEYS},'observations':[]})
            entry['observations'].append(row)
        inventory.append({'id':source['id'],'rows':len(rows),'prefix':source['state_variables']['artifact_prefix']})
        with (out/'progress.jsonl').open('a') as f:
            f.write(json.dumps({'fraction':(si+1)/len(completed),'metrics':{'source_arms':si+1}})+'\n')
    # The two cancelled primary settings have no complete table. Repair their
    # full planned grid explicitly, rather than silently dropping these cells.
    for tau in (.05,.1):
        for alg in ('reward','ipo','dpo'):
            for alpha in (ALPHAS if alg=='reward' else [None]):
                for start in (.001,1.):
                    params=dict(family='F3',n=3,c=0.,weight_index=2,tau=tau,lam=1.,
                                algorithm=alg,alpha=float(alpha) if alpha is not None else None,
                                start=start,actual_b=min(.01,.1/alpha) if alpha else .01,
                                fixed_b_sensitivity=False)
                    grouped.setdefault(key(params),{'parameters':params,'observations':[]})
    manifest=[]
    for _,entry in sorted(grouped.items(),key=lambda kv:json.dumps(kv[0])):
        p=entry['parameters'];P=family(p['family'],p['n'],p['c'],p['weight_index'])
        r,x=equilibrium(P,p['tau'],p['lam'],p['algorithm'])
        J,Q,H,K=linearization(P,p['tau'],p['lam'],p['alpha'] or 1.,p['algorithm'],r,x)
        F=step_matrix(J,H,K,p['tau'],p['alpha'] or 1.,p['actual_b'],p['algorithm'])
        eigen=np.linalg.eigvals(F).astype(complex); discrete_rates=np.log(eigen)/p['actual_b']
        entry.update(P=P.tolist(),rstar=r.tolist(),xstar=x.tolist(),fixed_point=softmax(x).tolist(),
                     flow_max_real_eigenvalue=float(max(np.linalg.eigvals(J).real)),
                     max_real_eigenvalue=float(max(discrete_rates.real)))
        disagree=any(o['raw_label']!=o['sampled_label'] for o in entry['observations'])
        repaired=p['family']=='F3' and p['weight_index']==2 and p['lam']==1.
        entry['role']='disagreement' if disagree else ('root_repair' if repaired else 'edge_support')
        entry['root_repair_required']=repaired
        entry['cell_id']=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()[:16]
        manifest.append(entry)
    # Include the full sampled grid as support: selecting only disagreements
    # selects mostly stable cells and cannot locate both sides of an edge.
    payload={'schema':1,'sources':inventory,'cells':manifest,
             'root_commit':'d8d169992b885ced42c29cd1bc79703c2a132964',
             'selection':'union of old label disagreements; all other unique cells are disclosed edge support; missing primary F3 cells added for root repair',
             'old_evidence_status':'not online; provenance only until online reproducibility check'}
    assert len(manifest)==2184, ('unexpected unique frozen-grid coverage',len(manifest))
    path=out/'shared/results/07b'/f'{os.environ["LOOP_RUN_ID"]}-manifest.json'
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(payload,allow_nan=False));store.put(path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    result={'metrics':{'manifest_cells':len(manifest),'disagreement_cells':sum(c['role']=='disagreement' for c in manifest),
                       'source_arms':len(inventory),'noise_law_slope':None},
            'state':{'scope':'manifest only; no dynamics','manifest_uri':os.environ['LOOP_GCS_DIR']+'/'+str(path.relative_to(out)),
                     'manifest_sha256':digest,'cells':[{'id':c['cell_id'],'role':c['role'],'parameters':c['parameters']} for c in manifest]},
            'cost':0.,'tracking_url':None}
    (out/'result.json').write_text(json.dumps(result));store.put(out/'result.json')
    print(json.dumps({k:v for k,v in result.items() if k!='state'}));print('MANIFEST',digest,flush=True)

if __name__=='__main__':main()
