"""Remote qualification of the revised setup; not a production grid rerun."""
import json
import os
from pathlib import Path
import numpy as np
from core import basis, family, fixed_point, hodge
from experiment import simulate
from delta import weighted_hodge

P,Y,truth=family('BT',0,.5,0)
V=basis(10)
assert np.max(abs(V.T@np.ones(10)))<1e-14
assert np.max(abs(V.T@V-np.eye(9)))<1e-14
p=np.arange(1,11,dtype=float);p/=p.sum()
assert weighted_hodge(Y,p)<1e-25
P,Y,_=family('F4',.5,1,0)
assert abs(weighted_hodge(Y,np.ones(10)/10)-hodge(Y))<1e-12
P,Y,truth=family('BT',0,.5,0)
r,res=fixed_point(P,.3,0,truth)
a=simulate(dict(P=P.tolist(),r=r.tolist(),tau=.3,lam=0,alpha=40,key='qual',
               kind='BT',draw=0,strength=.5,kappa_target=None,cyclic_share_kappa=hodge(Y),
               starts=[.001],horizon_override=200.))
assert len(a['rows'])==1
assert a['rows'][0]['horizon']==200
assert a['rows'][0]['label']=='converged'
assert len(a['traces'][0]['z_final'])==18
out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True)
(out/'progress.jsonl').write_text(json.dumps({'fraction':1,'metrics':{'control_pass':1}})+'\n')
(out/'result.json').write_text(json.dumps({'metrics':{'control_pass':1,'bt_window_cells':0,'probit_window_cells':0,'label_agreement':1},'state':{'tests':'centered basis, weighted Hodge, BT convergence, single-start extended horizon and full endpoint'},'cost':0,'tracking_url':None}))
print('PASS delta qualification')
