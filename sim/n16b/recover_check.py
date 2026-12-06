"""Remote regression checks for recovery; cap failure is observed before recovery succeeds."""
import json,os,time
from pathlib import Path
import numpy as np
from sim.n16b import driver as d
from sim.n16b import recover as r
from sim.n16b.check import run

def check():
    run()
    P=d.core.F1(3,.2);x=np.zeros(3)
    task=dict(kind='flow',P=P,x=x,tau=.3,tau_index=10,lam=.5,algo='dpo',alpha=1.,start='small',size=1e-3,cell_seconds=1e-8)
    old=d.trajectory(task)[0]
    assert old['label']=='timeout' and not old['resolved'],old
    got=r.flow_cell(task,old,20.)
    assert got['agree'] and got['resolved'] and got['label']=='converged',got
    uncapped=d.trajectory(dict(task,cell_seconds=20.))[0]
    assert uncapped['agree'] and abs(np.array(got['p_end'])-np.array(uncapped['p_end'])).sum()<1e-7
    raw=d.maps(dict(task,kind='map',algo='ipo',cell_seconds=1e-8))[0]
    assert not raw['resolved']
    fixed=r.map_cell(dict(task,kind='map',algo='ipo'),raw,20.)
    assert fixed['resolved'] and fixed['agree'],fixed
    assert old['label']=='timeout', 'Original record was mutated'
    return {'label_agreement':1.,'control_pass':1.}
if __name__=='__main__':
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True)
    d.progress(out,0,phase='controls');m=check();d.write(out/'result.json',dict(metrics=m,state={'scope':'Recovery control; excludes empirical prediction'},cost=0.,tracking_url=None));d.progress(out,1,**m)
