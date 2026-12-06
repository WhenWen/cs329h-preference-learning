"""Independent numerical controls. Run on a compute host, never on the login host."""
import json
import os
import time
from pathlib import Path
import numpy as np
from scipy.special import softmax, logsumexp
from model import Model, normal_form
from storage import Store
from labels import classify


def controls():
    rng = np.random.default_rng(40)
    errors = []
    # Regression: saturated sampling makes the weighted gradient tiny while
    # the unweighted BT residual is large; never call this an equilibrium.
    label_inputs=dict(state_norm=50.,distance=1.5,amplitude=1e-12,speed=1e-12,
                      unweighted_residual=.2,final_eigenvalue=0.,minimum_probability=1e-40,
                      drift=0.,recurrent=False,capped=False)
    assert classify(**label_inputs)=='boundary_slow'
    assert classify(**dict(label_inputs,state_norm=1e-9,distance=1e-10))=='converged'
    assert classify(**dict(label_inputs,unweighted_residual=1e-12,final_eigenvalue=-.2))=='nonuniform_stationary_candidate'
    assert classify(**dict(label_inputs,amplitude=.2,speed=.1,recurrent=True))=='limit_cycle_candidate'
    assert classify(**dict(label_inputs,amplitude=.2,speed=.1,recurrent=True,capped=True))=='unresolved'

    details = []
    # Analytically known planar normal form: l1 = 2*s/omega for unit right eigenvector.
    for s in [-1., 1.]:
        omega = 1.7
        J = np.array([[0., -omega], [omega, 0.]])
        f2 = lambda z: 0*z
        f3 = lambda z: s*z*(z@z)
        h = normal_form(J, f2, f3)
        err = abs(h['l1'] - 2*s/omega)
        assert err < 1e-10, (s, h)
        errors.append(err)
        details.append(dict(control='canonical_hopf', sign=s, **h))
    # Existing sim/check.py examples, checked independently by central differences.
    for n,c,tau in [(3,.3,.1),(5,.2,.1),(9,.1,.1)]:
        m = Model(n,c,tau)
        lo,hi = m.edges()
        for alpha,stable in [(lo/3,True),(lo*1.2,False),(4*n,False),(hi/1.2,False),(hi*3,True)]:
            J = m.jac_zero(alpha)
            E = np.eye(m.d)*1e-5
            fd = np.column_stack([(m.flow(e,alpha)-m.flow(-e,alpha))/(2e-5) for e in E])
            err = np.max(np.abs(fd-J))/max(1.,np.max(np.abs(J)))
            assert err < 1e-8, err
            eig = np.linalg.eigvals(J)
            assert (eig.real.max()<0)==stable
            errors.append(float(err))
        for alpha in [lo,hi]:
            h=m.hopf(alpha)
            assert h['pair_isolated'] and h['eigen_residual']<1e-7
            assert abs(h['real_part'])<1e-7
            assert abs(h['frequency']-np.sqrt(alpha/(4*n)))<1e-6
            details.append(dict(control='T4c_edge',n=n,c=c,tau=tau,alpha=alpha,**h))
        # Independent Jacobian at a nonzero state catches omitted gradient terms.
        z=rng.normal(size=m.d)*.3
        J=m.jac(z,4*n)
        E=np.eye(m.d)*1e-5
        fd=np.column_stack([(m.flow(z+e,4*n)-m.flow(z-e,4*n))/(2e-5) for e in E])
        err=np.max(np.abs(fd-J))/max(1.,np.max(np.abs(J)))
        assert err<1e-8,err
        errors.append(float(err))
        v=rng.normal(size=m.d); v/=np.linalg.norm(v)
        rem=[]
        for eps in [.04,.02,.01]:
            f2,f3=m.taylor(eps*v,4*n)
            rem.append(np.linalg.norm(m.flow(eps*v,4*n)-m.jac_zero(4*n)@(eps*v)-f2-f3))
        assert min(rem[0]/rem[1],rem[1]/rem[2])>12, rem
        assert np.linalg.norm(m.flow(np.zeros(m.d),1))<1e-14
    # IPO Lyapunov identity from sim/check2.py, unrelated to our Taylor implementation.
    n,tau=6,.2
    a=rng.uniform(-.4,.4,(n,n)); a=(a-a.T)/2
    rho=rng.dirichlet(np.ones(n)*3); mu=rng.dirichlet(np.ones(n))
    kl=lambda p,q: np.sum(p*np.log(p/q))
    energy=lambda p: tau*logsumexp(np.log(rho)+a@p/tau)+tau*kl(p,rho)
    br=softmax(np.log(rho)+a@mu/tau); h=1e-6
    err=abs((energy(mu+h*(br-mu))-energy(mu-h*(br-mu)))/(2*h)+energy(mu)+tau*kl(br,mu))
    assert err<1e-8,err
    errors.append(float(err))
    return dict(control_max_error=max(errors), checks=len(errors), details=details)


if __name__=='__main__':
    start=time.monotonic()
    out=controls()
    root=Path(os.environ['LOOP_RUN_DIR']); root.mkdir(parents=True,exist_ok=True)
    control_dir=root/'shared'/'results'/'hopf'
    control_dir.mkdir(parents=True,exist_ok=True)
    runid=os.environ['LOOP_RUN_ID']
    (control_dir/f'{runid}-control.json').write_text(json.dumps(out,indent=2))
    store=Store('qualification')
    store.save_task(dict(alpha_id='control',start_id='roundtrip',control_max_error=out['control_max_error']),[])
    restored=store.restore()
    assert any(e['row']['control_max_error']==out['control_max_error'] for e in restored)
    store.upload_tree(root/'shared')
    result=dict(metrics=dict(control_max_error=out['control_max_error'],bistable_cells=0,label_agreement=1.,checks=out['checks']),
                state=dict(scope='analytic and numerical qualification, no production trajectory conclusion',
                           exploitability_E0=0.,regularized_gap_Etau=0.,oscillation_amplitude=0.,
                           cyclic_share_kappa=1.,max_real_eigenvalue=0.),
                artifacts=store.uri+'/keep/',
                cost=0., tracking_url=None,wall_seconds=time.monotonic()-start)
    (root/'result.json').write_text(json.dumps(result,indent=2))
    (root/'progress.jsonl').write_text(json.dumps(dict(fraction=1.,metrics=result['metrics']))+'\n')
    print(json.dumps(result),flush=True)
