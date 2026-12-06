"""Remote-only final read: retain original rows, repair rejected starts, pool curves."""
import json
import os
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
from scipy.optimize import root, least_squares
from scipy.special import expit, softmax
from scipy.spatial.distance import pdist
from google.cloud import storage
from core import basis, equation, diagnostics, gap, bt_fit
from run import Store, write_json, figures, summarize
from test_core import check

RUNS=dict(zip(range(224,233),('F2','F3','F4k0','F4k1','F4k2','F4k3','F4k4','F5','random')))
SOURCE='kaiyuew/research-loop/rloop-73aae347-'


def retry(task):
    index,row,P=task; P=np.array(P); Q=basis(len(P)); tau=row['tau']; alg=row['algorithm']
    start=Q.T@np.array(row['initial_logits'])
    def f(z): return equation(z,P,tau,alg)
    def residual(z):
        res=float(max(abs(f(z)[0])))
        if alg=='dpo':
            r=tau*(Q@z); p=softmax(Q@z)
            res=max(res,float(max(abs((expit(r[:,None]-r[None,:])-P)@p))))
        return res
    attempts=[]; best=None
    # Each retry uses the SAME saved initial logits, with a smaller initial trust region.
    # No successful canonical policy is used as a restart or as an acceptance target.
    for factor in (() if row.get('repair_attempts') else (.1,.01,1.)):
        out=root(f,start,jac=True,method='hybr',options={'xtol':1e-11,'maxfev':10000,'factor':factor})
        rr=residual(out.x); attempts.append({'method':f'hybr_factor_{factor}','residual':rr})
        if best is None or rr<best[0]: best=(rr,out.x)
        if rr<1e-10: break
    if best is not None and best[0]>=1e-10:
        for method in ('trf','dogbox'):
            out=least_squares(lambda z:f(z)[0],start,jac=lambda z:f(z)[1],method=method,
                              x_scale='jac',ftol=1e-14,xtol=1e-14,gtol=1e-14,max_nfev=10000)
            rr=residual(out.x); attempts.append({'method':method+'_scaled','residual':rr})
            if rr<best[0]: best=(rr,out.x)
            if rr<1e-10: break
    if best is None or best[0]>=1e-10:
        # Same fixed-point equation, with an exactly refitted BT reward as residual.
        # This avoids evaluating sigmoid derivatives at the rejected saturated reward.
        def mapped(z):
            pp=softmax(Q@z); rstar,_=bt_fit(P,pp)
            S=expit(rstar[:,None]-rstar[None,:]); W=S*(1-S)*pp[None,:]
            H=Q.T@(np.diag(W.sum(axis=1))-W)@Q
            Jp=np.diag(pp)-np.outer(pp,pp)
            dr=-np.linalg.lstsq(H,Q.T@(S-P)@Jp@Q,rcond=1e-14)[0]
            return tau*z-Q.T@rstar,tau*np.eye(len(z))-dr
        for factor in (.1,1.):
            try:
                out=root(mapped,start,jac=True,method='hybr',options={'xtol':1e-11,'maxfev':3000,'factor':factor})
                rr=residual(out.x); attempts.append({'method':f'exact_BT_map_factor_{factor}','residual':rr})
                if best is None or rr<best[0]:best=(rr,out.x)
                if rr<1e-10:break
            except (RuntimeError,np.linalg.LinAlgError) as err:
                attempts.append({'method':'exact_BT_map','error':str(err)})
        if best is None or best[0]>=1e-10:
            try:
                out=least_squares(lambda z:mapped(z)[0],start,jac=lambda z:mapped(z)[1],
                                  xtol=1e-13,gtol=1e-13,ftol=1e-13,max_nfev=3000)
                rr=residual(out.x);attempts.append({'method':'exact_BT_map_trf','residual':rr})
                if best is None or rr<best[0]:best=(rr,out.x)
            except (RuntimeError,np.linalg.LinAlgError) as err:
                attempts.append({'method':'exact_BT_map_trf','error':str(err)})
    if best is None:best=(row['residual'],Q.T@np.array(row['logits']))
    rr,z=best; p=softmax(Q@z); ok=bool(rr<1e-9)
    fixed={**row,'success':ok,'residual':rr,'p':p.tolist(),'logits':(Q@z).tolist(),
           'repair_attempts':row.get('repair_attempts',[])+attempts,'original_residual':row.get('original_residual',row['residual'])}
    if ok:
        if min(p)>1e-250: fixed.update(diagnostics(P,p,tau,alg))
        else: fixed.update(exploitability_E0=float(max((P-.5)@p)),regularized_gap_Etau=gap(P,p,tau),max_real_eigenvalue=None,eigenvalue_unresolved_boundary=True)
    return index,fixed


def main():
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    archive=out/'source';archive.mkdir(exist_ok=True)
    bucket=storage.Client().bucket('marin-us-central1'); store=Store()
    def fetch(run,group):
        rid=f'r{run:04}'; paths={}
        for suffix in ('rows','matrices'):
            name=f'block5_{group}_{rid}_{suffix}.json'; path=archive/name
            bucket.blob(SOURCE+rid+'/block5/'+name).download_to_filename(str(path)); paths[suffix]=path
        records={}
        for name in ('result.json','progress.jsonl','stdout.log'):
            path=archive/(rid+'_'+name)
            bucket.blob(SOURCE+rid+'/'+name).download_to_filename(str(path))
            records[name]=path.read_text()
        result=json.loads(records['result.json']); snaps=[json.loads(s) for s in records['progress.jsonl'].splitlines()]
        assert snaps[-1]['fraction']==1.,rid
        assert 'Traceback (most recent call last)' not in records['stdout.log'],rid
        return rid,paths,result,len(snaps)
    # Read control and its logs separately; never pool its curves with the production cells.
    control={}
    for name in ('result.json','progress.jsonl','stdout.log'):
        path=archive/('r0223_'+name);bucket.blob(SOURCE+'r0223/'+name).download_to_filename(str(path));control[name]=path.read_text()
    cm=json.loads(control['result.json'])['metrics']
    assert cm['solver_failures']==0 and cm['control_max_error']<1e-8
    control_error=check()
    rows=[]; matrices={}; receipts=[]
    with ThreadPoolExecutor(max_workers=9) as pool:
        for rid,paths,result,ns in pool.map(lambda pair:fetch(*pair),RUNS.items()):
            rr=json.loads(paths['rows'].read_text()); rows.extend({**r,'source_run':rid} for r in rr)
            for case in json.loads(paths['matrices'].read_text()): matrices[case['name']]=case['P']
            receipts.append({'run':rid,'metrics':result['metrics'],'progress_records':ns,'rows':len(rr)})
    assert len(matrices)==317,len(matrices)
    original_bad=[r for r in rows if r.get('success') is False]
    old_patches=[]
    previous=os.environ.get('BLOCK5_PATCH_SOURCE')
    if previous:
        path=out/'previous_patches.json'
        bucket.blob(SOURCE+previous+'/block5_review/repaired_rows.json').download_to_filename(str(path))
        old_patches=json.loads(path.read_text())
        keyed={(r['matrix'],r['algorithm'],r['tau'],r['start']):r for r in old_patches}
        rows=[keyed.get((r.get('matrix'),r.get('algorithm'),r.get('tau'),r.get('start')),r) if r['kind']=='fixed' else r for r in rows]
    bad=[(i,r,matrices[r['matrix']]) for i,r in enumerate(rows) if r.get('success') is False]
    assert all(r['kind']=='fixed' for _,r,_ in bad),Counter(r['kind'] for _,r,_ in bad)
    write_json(out/'rejected_original_rows.json',[r for _,r,_ in bad])
    print('Rejected starts by algorithm:',dict(Counter(r['algorithm'] for _,r,_ in bad)),flush=True)
    with (out/'progress.jsonl').open('a') as f:f.write(json.dumps({'fraction':.1,'metrics':{'original_failures':len(bad)}})+'\n')
    patches=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for count,(i,r) in enumerate(pool.map(retry,bad),1):
            rows[i]=r; patches.append(r)
            if count%25==0:
                with (out/'progress.jsonl').open('a') as f:f.write(json.dumps({'fraction':.1+.7*count/len(bad),'metrics':{'retried':count,'still_failed':sum(not p['success'] for p in patches)}})+'\n')
    new_keys={(r['matrix'],r['algorithm'],r['tau'],r['start']) for r in patches}
    patches += [r for r in old_patches if (r['matrix'],r['algorithm'],r['tau'],r['start']) not in new_keys]
    write_json(out/'repaired_rows.json',patches)
    groups=defaultdict(list)
    for r in rows:
        if r['kind']=='fixed': groups[(r['matrix'],r['algorithm'],r['tau'])].append(r)
    census=[]
    for (name,alg,tau),rr in groups.items():
        assert len(rr)==50
        good=[r for r in rr if r['success']]; ps=np.array([r['p'] for r in good])
        diameter=float(max(pdist(ps,metric='cityblock'),default=0.)) if len(ps) else None
        census.append({'matrix':name,'algorithm':alg,'tau':tau,'starts':len(rr),'successful':len(good),
                       'l1_diameter':diameter,'max_gap':max((r['regularized_gap_Etau'] for r in good),default=None),
                       'max_E0':max((r['exploitability_E0'] for r in good),default=None),
                       'max_residual':max((r['residual'] for r in good),default=None)})
    write_json(out/'fixed_point_census.json',census)
    write_json(out/'source_receipts.json',receipts)
    metrics=summarize(rows);metrics.update(control_max_error=control_error,original_solver_failures=len(original_bad),
        repaired_solver_failures=sum(p['success'] for p in patches),matrices=len(matrices))
    def stats(kind,key):
        vals=[r[key] for r in rows if r['kind']==kind and r.get(key) is not None]
        return {'n':len(vals),'null':sum(r['kind']==kind and r.get(key) is None for r in rows),
                'min':float(min(vals)) if vals else None,'median':float(np.median(vals)) if vals else None,
                'max':float(max(vals)) if vals else None,
                'q10':float(np.quantile(vals,.1)) if vals else None,'q90':float(np.quantile(vals,.9)) if vals else None}
    details={'metrics':metrics,'cubic':stats('cubic_slope','c3_slope'),'bias_near':stats('bias_slope','bias_slope_near_onpolicy'),
        'bias_far':stats('bias_slope','bias_slope_far'),'bt_invariance':stats('bt_invariance','distance'),
        'borda_ties':stats('borda','tie_reward_error'),
        'ipo_max_gap':max(c['max_gap'] for c in census if c['algorithm']=='ipo'),
        'ipo_max_diameter':max(c['l1_diameter'] for c in census if c['algorithm']=='ipo'),
        'dpo_max_diameter':max(c['l1_diameter'] for c in census if c['algorithm']=='dpo'),
        'failure_algorithms':dict(Counter(r['algorithm'] for _,r,_ in bad)),
        'failure_temperatures':dict(Counter(str(r['tau']) for _,r,_ in bad)),
        'cubic_floor_sensitivity_max':max(abs(r['c3_slope']-r['c3_slope_floor2']) for r in rows if r['kind']=='cubic_slope' and r['c3_slope'] is not None and r['c3_slope_floor2'] is not None),
        'bias_min_bound_slack':min(r['bound_slack'] for r in rows if r['kind']=='bias'),
        'dpo_temperature_curve':[]}
    for tau in sorted({c['tau'] for c in census if c['algorithm']=='dpo'}):
        cs=[c for c in census if c['algorithm']=='dpo' and c['tau']==tau]
        vals=[c['max_E0'] for c in cs if c['max_E0'] is not None]
        details['dpo_temperature_curve'].append({'tau':tau,'matrices':len(vals),'median_E0':float(np.median(vals)),'max_E0':float(max(vals))})
    write_json(out/'pooled_review.json',details)
    tag='block5_pooled_'+os.environ['LOOP_RUN_ID'];figures(rows,out,tag)
    for path in out.iterdir():
        if path.is_file() and path.name not in ('progress.jsonl','result.json'):
            prefix='keep/block5_review/' if path.suffix in ('.png','.pdf') else 'block5_review/'
            store.put(path,prefix+path.name)
    state={key:max((r[key] for r in rows if r.get(key) is not None),default=None) for key in ('exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','cyclic_share_kappa')}
    state.update(oscillation_amplitude=None,scope='Pooled fixed-point census with targeted numerical retries only; no trajectories.')
    write_json(out/'result.json',{'metrics':metrics,'state':state,'cost':0.,'tracking_url':'','artifacts':os.environ['LOOP_GCS_DIR']+'/block5_review/'})
    with (out/'progress.jsonl').open('a') as f:f.write(json.dumps({'fraction':1.,'metrics':metrics})+'\n')
    print(json.dumps(details),flush=True)

if __name__=='__main__':main()
