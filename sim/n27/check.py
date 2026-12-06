"""Remote qualification; assertions are known mathematical controls, not study data."""
import json, os
from pathlib import Path
import numpy as np
from scipy.special import expit

def tests():
    from sim.n27.metrics import graph, analyze
    z=np.zeros((4,4)); assert not graph(z)['cycle']
    # A strict Condorcet winner does not rule out a cycle below it.
    z[0,1:]=1; z[1,2]=z[2,3]=z[3,1]=1; z=z-z.T
    g=graph(z); assert g['cycle'] and g['strict_winner']==0
    # A graph with ties can have a four-cycle and no circular triad.
    z=np.zeros((4,4)); z[0,1]=z[1,2]=z[2,3]=z[3,0]=1; z=z-z.T
    assert graph(z)['cycle'] and graph(z)['circular_triads']==0
    r=np.array([1., .2, -.3, -.9]); L=r[:,None]-r[None,:]
    a=analyze(L,0)
    assert a['bt_top1']==a['borda_top1']==a['ml_top1']==1
    assert not a['cycle'] and a['correct_in_ml_support']==1
    for v in a['temperatures']:
        assert v['ipo_residual']<1e-8 and v['dpo_residual']<1e-8
        assert v['ipo_top1']==v['dpo_top1']==1
    L=np.zeros((4,4)); L[0,1]=L[1,2]=L[2,0]=2; L=L-L.T
    L[:3,3]=2; L[3,:3]=-2
    a=analyze(L,0); assert a['cycle'] and abs(a['ml_policy'][0]-1/3)<1e-8
    assert abs(a['borda_top1']-1/3)<1e-8
    perm=np.array([3,2,0,1]); b=analyze(L[np.ix_(perm,perm)],2)
    for key in ['borda_top1','bt_top1','ml_top1','correct_in_ml_support']:
        assert abs(a[key]-b[key])<1e-7,(key,a[key],b[key])
    assert max(t['ipo_residual'] for t in a['temperatures'])<1e-8
    from sim.n27.read import ci, row_analysis, summarize
    from sim.n27.metrics import logits
    pairs=[]
    for i in range(4):
        for j in range(i+1,4):
            pairs.append(dict(i=i,j=j,first={'logit':float(L[i,j])+1.,'cap_hit':False,'trace_tokens':0,'ab_mass':1.},reverse={'logit':-float(L[i,j])+1.,'cap_hit':False,'trace_tokens':0,'ab_mass':1.}))
    record=dict(id='fixture',subset='fixture',config='fixture',correct=0,pairs=pairs)
    assert np.max(abs(logits(record)-L))<1e-12
    analyzed=row_analysis(record); json.dumps(analyzed)
    table=summarize([analyzed]); assert len(table)>20; json.dumps(table)
    c=ci([1.,1.,1.]); assert c['mean']==c['low']==c['high']==1.
    c=ci([]); assert c['mean'] is None and c['n']==0
    return {'control_pass':1.,'label_agreement':1.,'cycle_incidence_27b':None,
            'ml_minus_borda_top1_accuracy_on_cyclic':None}

def main():
    out=Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True,exist_ok=True)
    (out/'progress.jsonl').write_text(json.dumps({'fraction':0,'metrics':{'phase':'controls'}})+'\n')
    m=tests()
    from sim.n27.data import load_items, REVISION
    items=load_items(); assert len(items)==1763, len(items)
    (out/'manifest.json').write_text(json.dumps({'revision':REVISION,'ids':[x['id'] for x in items],
        'count':len(items),'subsets':sorted(set(x['subset'] for x in items))}))
    m['dataset_items']=len(items); m['anonymous_download']=1.
    (out/'result.json').write_text(json.dumps({'metrics':m,'state':{'scope':'analytic and data qualification',
        'exploitability_E0':None,'regularized_gap_Etau':None,'max_real_eigenvalue':None,
        'oscillation_amplitude':None,'cyclic_share_kappa':None},'cost':0.,'tracking_url':''}))
    (out/'progress.jsonl').open('a').write(json.dumps({'fraction':1,'metrics':m})+'\n')
    print(json.dumps(m))
if __name__=='__main__': main()
