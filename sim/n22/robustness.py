"""n22 prompt bootstrap and cycle-edge certificates; compute hosts only."""
import argparse, concurrent.futures, hashlib, json, os, time
from pathlib import Path
import numpy as np
from scipy.special import expit

PREDICTIONS={'trace_averaged_minus_single_trace_prevalence_27b':None,'robust_cycle_share_edge_gt_005_median':None}
STATE={k:None for k in ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa']}

def flags(P):
    P=np.asarray(P,dtype=float);n=len(P)
    if P.shape!=(n,n) or n<3 or not np.isfinite(P).all() or np.min(P)<0 or np.max(P)>1 or not np.allclose(P+P.T,1,atol=1e-12) or not np.allclose(np.diag(P),.5):
        raise ValueError('Invalid preference matrix')
    A=P-.5;off=~np.eye(n,dtype=bool)
    strict=np.all((A>1e-8)|~off,axis=1)
    weak=np.all((A>=-1e-8)|~off,axis=1)
    # Widest-path closure: diag[i] is the strongest bottleneck of a directed cycle through i.
    edge=np.where(A>1e-8,A,0.);reach=edge.copy()
    for k in range(n):reach=np.maximum(reach,np.minimum(reach[:,k,None],reach[None,k,:]))
    margin=float(np.max(np.diag(reach)))
    in_cycle=(edge>0)&(reach.T>0)
    weakest=float(np.min(edge[in_cycle])) if in_cycle.any() else 0.
    return dict(no_condorcet=int(not strict.any()),no_weak_condorcet=int(not weak.any()),winner=int(np.argmax(strict)) if strict.any() else None,
                any_cycle=int(margin>0),cycle_margin=margin,weakest_cycle_edge=weakest,
                robust_002=int(margin>.02),robust_005=int(margin>.05),
                conservative_002=int(weakest>.02),conservative_005=int(weakest>.05),
                exact_tie_pairs=int(np.sum(np.abs(A[np.triu_indices(n,1)])<=1e-8)))

def bootstrap(values,clusters,seed=0,resamples=2000):
    values=np.asarray(values,float)
    if not len(values):raise ValueError('No bootstrap observations')
    labels=sorted(set(clusters));ix={c:i for i,c in enumerate(labels)}
    sums=np.zeros(len(labels));counts=np.zeros(len(labels))
    for v,c in zip(values,clusters):sums[ix[c]]+=v;counts[ix[c]]+=1
    rng=np.random.default_rng(seed);draw=rng.integers(0,len(labels),(resamples,len(labels)))
    means=sums[draw].sum(1)/counts[draw].sum(1)
    return np.quantile(means,[.025,.975]).tolist()

def wilson(values):
    n=len(values);p=float(np.mean(values));z=1.95996398454
    center=(p+z*z/(2*n))/(1+z*z/n);rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [float(center-rad),float(center+rad)]

def combine_trace_pairs(trace_pairs):
    if len(trace_pairs)!=8:raise ValueError('Exactly eight traces required')
    keys=[(p['i'],p['j']) for p in trace_pairs[0]]
    if any([(p['i'],p['j']) for p in ps]!=keys for ps in trace_pairs):raise ValueError('Trace pair mismatch')
    output=[]
    for k,(i,j) in enumerate(keys):
        r=dict(i=i,j=j)
        for order in ['first','reverse']:
            scores=[ps[k][order] for ps in trace_pairs]
            if any(s.get('censored',False) for s in scores):raise ValueError('Censored A/B logit cannot enter trace average')
            da=float(np.mean([s['logit_a'] for s in scores]));db=float(np.mean([s['logit_b'] for s in scores]))
            r[order]=dict(logit_a=da,logit_b=db,p_a=float(expit(da-db)),ab_mass=float(np.mean([s['ab_mass'] for s in scores])),
                           trace_probability_mean=float(np.mean([s['p_a'] for s in scores])),trace_count=8,
                           cap_hits=sum(int(s.get('cap_hit',False)) for s in scores),trace_tokens=sum(s.get('trace_tokens',0) for s in scores),
                           censored=False)
        output.append(r)
    return output

def groups():return json.loads(Path('sim/n22/sources.json').read_text())

def read_group(group,want=None):
    import fsspec
    want=set(group['expected_ids'] if want is None else want)
    selected=[s for s in group['sources'] if want.intersection(s['item_ids'])]
    def read(s):
        uri=s['store'].rstrip('/')+'/keep/run/matrices.jsonl'
        try:
            with fsspec.open(uri,'rb') as f:raw=f.read()
        except FileNotFoundError:
            # Older archival layout used the store root (also handled by n16g's audit).
            uri=s['store'].rstrip('/')+'/matrices.jsonl'
            with fsspec.open(uri,'rb') as f:raw=f.read()
        records={r['id']:r for r in map(json.loads,raw.decode().splitlines())}
        owned=want.intersection(s['item_ids'])
        return {i:dict(records[i],source_run=s['run']) for i in owned if i in records},dict(run=s['run'],uri=uri,sha256=hashlib.sha256(raw).hexdigest(),missing=sorted(owned-records.keys()))
    records={};provenance=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for rs,meta in pool.map(read,selected):
            if records.keys()&rs.keys():raise ValueError('Duplicate source ownership')
            records.update(rs);provenance.append(meta)
    if not records:raise RuntimeError('No matrix data found')
    return records,provenance

def find_group(judge,mode,dataset='mt'):
    return next(g for g in groups() if (g['judge'],g['mode'],g['dataset'])==(judge,mode,dataset))

def write_result(out,metrics,state=None,cost=0):
    r=dict(metrics=dict(PREDICTIONS,**metrics),state=dict(STATE,**(state or {})),cost=cost,tracking_url=None)
    (out/'result.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    progress(out,1,r['metrics'])
    return r

def progress(out,f,metrics):
    with (out/'progress.jsonl').open('a') as h:h.write(json.dumps(dict(fraction=f,metrics=metrics),allow_nan=False)+'\n')

def analyze(records,group):
    items={x['id']:x for x in json.loads(Path('sim/n16/items.json').read_text())['items']}
    rows=[]
    for id,r in sorted(records.items()):
        for view in ['logit_average','average','first','reverse']:
            P=r['matrices'][view];f=flags(P)
            # Independently verify the saved strict/weak-winner classification.
            for k in ['no_condorcet','no_weak_condorcet']:
                if k in r.get('stats',{}).get(view,{}) and f[k]!=int(r['stats'][view][k]):raise ValueError(f'Saved flag mismatch {id} {view} {k}')
            turn=items[id]['turn'];cluster=id.rsplit('-',1)[0] if group['dataset']=='mt' else id
            rows.append(dict(id=id,turn=turn,cluster=cluster,view=view,source_run=r.get('source_run'),**f))
    summaries=[]
    for view in ['logit_average','average','first','reverse']:
        rr=[r for r in rows if r['view']==view];n=len(rr)
        s=dict(view=view,items=n,expected_items=len(group['expected_ids']),complete=n==len(group['expected_ids']))
        for key in ['no_condorcet','no_weak_condorcet','any_cycle']:
            vs=[r[key] for r in rr]
            s['share_'+key]=float(np.mean(vs));s[key+'_ci95']=bootstrap(vs,[r['id'] for r in rr]);s[key+'_wilson95']=wilson(vs)
            if group['dataset']=='mt':s[key+'_question_cluster_ci95']=bootstrap(vs,[r['cluster'] for r in rr])
        no=[r for r in rr if r['no_condorcet']]
        s['no_winner_count']=len(no)
        for k in ['robust_002','robust_005','conservative_002','conservative_005']:
            s[k+'_among_no_winner']=float(np.mean([r[k] for r in no])) if no else None
            s[k+'_all_prompts']=float(np.mean([r[k]*r['no_condorcet'] for r in rr]))
        summaries.append(s)
    return rows,summaries

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--group',type=int);ap.add_argument('--control',action='store_true');a=ap.parse_args()
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True);progress(out,0,{'phase':'imports'})
    if a.control:
        import unittest
        from sim.n22.test_robustness import Controls
        result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Controls))
        if not result.wasSuccessful():raise RuntimeError('Scientific controls failed')
        from sim.n16.check import tests;tests()
        write_result(out,dict(control_pass=1,tests_run=result.testsRun),dict(note='Known BT, RPS, tie and four-cycle controls; not empirical evidence'))
        return
    group=groups()[a.group];records,provenance=read_group(group);progress(out,.4,{'loaded_items':len(records)})
    rows,summaries=analyze(records,group)
    (out/'source-hashes.json').write_text(json.dumps(provenance,indent=2))
    (out/'prompt-flags.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    # Compact static records let a later reader assemble across cloud pools without rereading the stores.
    (out/'baseline.jsonl').write_text(''.join(json.dumps(dict(id=k,matrices=v['matrices'],stats=v['stats'],source_run=v['source_run']))+'\n' for k,v in records.items()))
    report=dict(group={k:v for k,v in group.items() if k!='sources'},summaries=summaries,missing_ids=sorted(set(group['expected_ids'])-records.keys()))
    (out/'bootstrap-summary.json').write_text(json.dumps(report,indent=2))
    import csv
    with (out/'bootstrap-summary.csv').open('w') as h:
        w=csv.DictWriter(h,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    primary=summaries[0];state={}
    for key in ['exploitability_E0','regularized_gap_Etau','cyclic_share_kappa']:
        vals=[v['stats']['logit_average'].get(key) for v in records.values()];vals=[x for x in vals if x is not None]
        state[key]=float(np.mean(vals)) if vals else None
    state.update(judge=group['judge'],mode=group['mode'],dataset=group['dataset'],group=a.group,note='Static matrices; no trajectory eigenvalues or amplitudes measured')
    write_result(out,dict(items=len(records),expected_items=len(group['expected_ids']),complete=int(primary['complete']),
                         share_no_condorcet=primary['share_no_condorcet'],robust_cycle_share_edge_gt_005=primary['robust_005_among_no_winner']),state)

if __name__=='__main__':main()
