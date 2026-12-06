"""Numerical regression for skew-game LP recovery; run on a compute host."""
import json, os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from sim.n16 import analysis
from sim.n16.check import tests


def checks():
    tests()
    # A presolver can reject a mathematically feasible game. The fallback must
    # preserve the exact constraints and recover a known equilibrium.
    original=analysis.linprog;calls=[]
    def reject_presolve(*args,**kwargs):
        calls.append(kwargs)
        if kwargs.get('options',{}).get('presolve',True):
            return SimpleNamespace(success=False,message='injected presolve infeasibility')
        return original(*args,**kwargs)
    A=np.array([[0,.3,-.3],[-.3,0,.3],[.3,-.3,0.]])
    with patch.object(analysis,'linprog',reject_presolve):
        analysis.checked_linprog(np.zeros(3),A_ub=A,b_ub=np.zeros(3),A_eq=np.ones((1,3)),b_eq=[1.],bounds=(0,1))
        p,support=analysis.maximal_lottery(A)
        st=analysis.matrix_stats(A+.5)
    assert np.allclose(p,1/3,atol=1e-8) and support==[0,1,2]
    assert abs(st['l1_borda_equilibrium_set'])<1e-8
    # Highly unequal cycle margins have the analytic null vector (b,c,a).
    for a,b,c in [(.49,1e-6,1e-4),(.49,1e-9,1e-5),(.49,1e-11,1e-8)]:
        A=np.array([[0,a,-c],[-a,0,b],[c,-b,0]])
        expected=np.array([b,c,a]);expected/=expected.sum()
        p,_=analysis.maximal_lottery(A)
        assert np.max(abs(p-expected))<1e-12,(p,expected)
    # Even support and a non-unique optimal face exercise exact LP fallback.
    A=np.array([[0,0,-1,1],[0,0,1,-1],[1,-1,0,0],[-1,1,0,0.]])
    p,support=analysis.maximal_lottery(A)
    assert support==[0,1,2,3] and np.max(A@p)<1e-14
    from sim.n16.exact_lottery import distance
    assert abs(distance(A,np.array([1.,0,0,0]))-1)<1e-12
    import tempfile
    from sim.n16.checkpoint import open_raw_store, open_store
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{'LOOP_GCS_DIR':'file://'+tmp}):
        identity={'fixture':'raw-before-analysis'}
        saved,save=open_raw_store(identity);assert saved is None
        pairs=[{'i':0,'j':1,'first':{'p_a':.8},'reverse':{'p_a':.2}}]
        save('item',pairs)
        # A fresh process after a failed analysis sees the scored item.
        restored,_=open_raw_store(identity)
        assert restored['item_id']=='item' and restored['pairs']==pairs
        complete,save_complete=open_store(identity)
        assert complete['records']==[]
        save_complete([{'id':'previous'}],[])
        complete,_=open_store(identity);assert complete['records']==[{'id':'previous'}]
    return {'control_pass':1,'fallback_attempts':sum(not x.get('options',{}).get('presolve',True) for x in calls)}

if __name__=='__main__':
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True,parents=True)
    (out/'progress.jsonl').write_text(json.dumps({'fraction':0,'metrics':{}})+'\n')
    m=checks();m.update({'share_no_condorcet':None,'share_no_condorcet_single_order':None})
    (out/'result.json').write_text(json.dumps({'metrics':m,'state':{'scope':'synthetic LP regression, not judge prevalence'},'cost':0,'tracking_url':None}))
    with (out/'progress.jsonl').open('a') as f:f.write(json.dumps({'fraction':1,'metrics':m})+'\n')
    print(json.dumps(m))
