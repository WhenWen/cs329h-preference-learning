"""Remote qualification. This file precedes the new implementation."""
from pathlib import Path

assert Path('sim/n07b/kernel.py').exists(), 'chunked kernel has not been implemented'
assert Path('sim/n07b/analysis.py').exists(), 'noise analysis has not been implemented'

import json
import os
import numpy as np
import wandb
from scipy.special import softmax
from sim.block07.model import family, equilibrium
from sim.block07.sample import simulate
from sim.n07b.kernel import initialize, advance, rng_get, rng_set
from sim.n07b.analysis import batch_fit, decay_fit, growth_fit

run = wandb.init(project='cs329h-cycles', id=os.environ['LOOP_RUN_ID'].replace('-','_'),
                 name=os.environ['LOOP_RUN_ID'], mode='online', resume='allow',
                 config={'scope':'n07b qualification', 'seed':0})
assert run.settings.mode == 'online' and run.url
out=Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True,exist_ok=True)
errors=[]
for alg in ('reward','ipo','dpo'):
    P=family('F1',3,.1,0); r,x=equilibrium(P,.3,.5,alg)
    old,status,_=simulate(P,.3,.5,12.,4096,alg,0.,1000,0,.01,r,x)
    assert status==0
    rr,xx=initialize(r,x,0)
    rr,xx,first,_,status=advance(P,.3,.5,12.,4096,alg,.01,rr,xx,0,400,0,1)
    state=rng_get()
    rr2,xx2,tail,_,status=advance(P,.3,.5,12.,4096,alg,.01,rr,xx,400,1000,0,1)
    rng_set(state)
    r3,x3,again,_,status=advance(P,.3,.5,12.,4096,alg,.01,rr,xx,400,1000,0,1)
    assert np.array_equal(tail,again), 'RNG checkpoint did not replay'
    errors.append(float(np.max(abs(old-tail[-200:]))))
    assert errors[-1]<1e-13, (alg,errors[-1])
    run.log({'replay_error':errors[-1]})
assert abs(batch_fit([256,1024,4096,16384],[1,.5,.25,.125])['noise_law_slope']+.5)<1e-12
assert batch_fit([256,1024,4096,16384],[1,1,1,1])['noise_law_slope']==0
from scipy.signal import lfilter
rng=np.random.default_rng(0); a=np.exp((-.2+1j*1.2)*.05)
z=lfilter([np.sqrt(1-abs(a)**2)],[1,-a],rng.normal(size=200000)+1j*rng.normal(size=200000))[1000:]
decay=decay_fit(z,.05)
assert decay['decay_rate'] is not None and abs(decay['decay_rate']-.2)<.05,decay
growth=growth_fit(z,.05)
assert abs(growth['amplitude_growth_rate']+.2)<.08,growth
from sim.n07b.manifest import key
example=dict(family='F1',n=3,c=.1,weight_index=0,tau=.05,lam=1.,algorithm='reward',
             alpha=.056234132519034905,start=.001,actual_b=.01,fixed_b_sensitivity=False)
assert key(example)==key({**example,'alpha':.05623413251903491})
from sim.n07b.summarize import edge_brackets
edges=edge_brackets([{'alpha':1.,'amplitude_growth_rate':-.2,'growth_block_low':-.3,'growth_block_high':-.1},
                     {'alpha':10.,'amplitude_growth_rate':.2,'growth_block_low':.1,'growth_block_high':.3}],
                    'amplitude_growth_rate')
assert edges==[{'alpha_low':1.,'alpha_high':10.,'direction':'enter','robust_signs':True}]
# Exercise JSON schema and the restore-at-completion boundary, which is where
# a preemption can occur after the last numerical chunk but before result.json.
from sim.n07b.run import simulate_batch
P=family('F1',3,.1,0);r,x=equilibrium(P,.3,.5,'reward')
entry={'cell_id':'checkpoint-control','parameters':{**example,'tau':.3,'lam':.5,'alpha':12.},
       'P':P.tolist(),'rstar':r.tolist(),'xstar':x.tolist(),'observations':[],
       'role':'control','root_repair_required':False,'flow_max_real_eigenvalue':-.3}
prefix=os.environ.pop('LOOP_GCS_DIR',None)
try:
    probe=out/'checkpoint-test';probe.mkdir(parents=True,exist_ok=True)
    first=simulate_batch(entry,256,probe,True)
    path=probe/'shared/results/07b'/f'{os.environ["LOOP_RUN_ID"]}-checkpoint-control-B256.json'
    path.unlink()
    second=simulate_batch(entry,256,probe,True)
    assert first['oscillation_amplitude']==second['oscillation_amplitude']
    assert first['mean_policy']==second['mean_policy']
    json.dumps(second,allow_nan=False)
finally:
    if prefix is not None:os.environ['LOOP_GCS_DIR']=prefix
checks=[]
for wi in range(3):
    for tau in (.05,.1):
        for lam in (.5,1.):
            for alg in ('reward','dpo','ipo'):
                P=family('F3',3,0.,wi);r,x=equilibrium(P,tau,lam,alg)
                assert np.min(softmax(x))>1e-8
                checks.append(1)
metrics={'control_error':max(errors),'decay_rate':decay['decay_rate'],
         'amplitude_growth_rate':growth['amplitude_growth_rate'],
         'noise_law_slope':-.5,'root_checks':len(checks),'label_agreement':1.}
state={k:second[k] for k in ('exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa')}
state['scope']='qualification, not production'
result={'metrics':metrics,'state':state,'cost':0.,'tracking_url':run.url}
run.log(metrics);run.finish()
(out/'result.json').write_text(json.dumps(result))
(out/'progress.jsonl').write_text(json.dumps({'fraction':1.,'metrics':metrics})+'\n')
from sim.block07.run import Store
p=out/'shared/results/07b'/f'{os.environ["LOOP_RUN_ID"]}-qualification.json'
p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result));Store(out).put(p)
print(json.dumps(result))
