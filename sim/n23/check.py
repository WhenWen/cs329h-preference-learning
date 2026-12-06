"""Controls for the n23 observable, Jacobian and strict/resolved denominators."""
import os,time
from pathlib import Path
import numpy as np
from sim.n16b import driver as d
from sim.n23.dynamics import augmented,run_task,score


def main():
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    from sim.n16b.check import run
    run()
    # An unresolved cell must never improve either numerator.
    s=score([dict(start='small',resolved=True,agree=True),dict(start='small',resolved=False,agree=False),
             dict(start='large',resolved=True,agree=False)])
    assert s['label_agreement']==.5 and s['pooled_resolved_only_agreement']==1 and s['cells_unresolved']==1
    P=d.flow.balanced(3,.2);model,f,j=augmented(P,.3)
    z=np.r_[[-.03,0,.03],[-.1,0,.1],[.2,.3,.5]];eye=np.eye(9);eps=1e-6
    fd=np.column_stack([(f(3,z+eps*e,12)-f(3,z-eps*e,12))/(2*eps) for e in eye])
    err=float(np.max(abs(fd-j(3,z,12))));assert err<1e-7,err
    # Preserve Arena's analytic stable-slow classification near a pure fixed point.
    from sim.r3.run_r3v2 import classify_tt
    from sim.r3.dyn import Model
    from scipy.special import expit
    utility=np.array([-2.,0.,2.]);bt=expit(utility[:,None]-utility[None,:])
    slow=classify_tt(Model(bt),utility/.05,.05,1.)
    assert slow['jclass']=='stable-slow',slow
    rows=[]
    for kind,tau,lam,expected in [('flow',.05,1.,'local_growth'),('flow',.3,1.,'converged'),
                                   ('flow',.05,0.,'converged'),('finite_average',.3,1.,'converged')]:
        task=dict(P=P,x=np.zeros(3),kind=kind,tau=tau,lam=lam,alpha=12.,start='small',size=.001,cell_seconds=90.)
        r=run_task(task);rows.append(d.stripped(r));assert r['label']==expected,(kind,tau,lam,r)
        d.progress(out,len(rows)/4,control_cells=len(rows))
    d.write(out/'control-cells.json',rows)
    d.write(out/'result.json',dict(metrics=dict(control_pass=1,augmented_jacobian_error=err,**score(rows)),state={
        'exploitability_E0':rows[-1]['exploitability_E0'],'regularized_gap_Etau':rows[-1]['regularized_gap_Etau'],
        'max_real_eigenvalue':rows[0]['max_real_eigenvalue'],'oscillation_amplitude':rows[-1]['oscillation_amplitude'],'cyclic_share_kappa':1},
        cost=(time.monotonic()-started)/3600,tracking_url=''))
if __name__=='__main__':main()
