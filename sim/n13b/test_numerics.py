"""Meaningful regression controls; run only on a compute host."""
import numpy as np

def check():
    from sim.n13b.model import Model
    from sim.n13b.orbits import shoot, continue_branch
    from sim.n13b.history import summarize
    errors=[]
    for lam in (1., .9, .5):
        m=Model(3,.2,.05,12.,lam)
        y=np.array([.1,-.2,.5,-.3]); h=1e-6; eye=np.eye(4)
        fd=np.column_stack([(m.rhs(0,y+h*d)-m.rhs(0,y-h*d))/(2*h) for d in eye])
        errors.append(float(np.max(abs(fd-m.jac(0,y)))))
    assert max(errors)<1e-7, errors
    assert np.linalg.eigvals(Model(3,.2,.05,.01,1).jac(0,np.zeros(4))).real.max()<0
    assert np.linalg.eigvals(Model(3,.2,.05,12.,1).jac(0,np.zeros(4))).real.max()>0
    # Full-state return alone at a frozen boundary is not a periodic orbit.
    m=Model(3,.2,.05,12.,1)
    t=np.linspace(0,100,101); y=np.tile([1.,-1.,20.,-20.],(101,1))
    s=summarize(m,t,y)
    assert not s['converged'] and not s['periodic_candidate'] and s['escape_observed_time'] is None, s
    growing=y.copy();growing[:,0]=t+1
    assert summarize(m,t,growing)['reward_growth_ratio']>1.1, 'reward envelopes must compare disjoint windows'
    t=np.linspace(0,100,5001)
    y=np.exp(-.08*t)[:,None]*np.column_stack((np.sin(t),np.cos(t),np.sin(t),np.cos(t)))
    assert not summarize(m,t,y)['periodic_candidate'], 'decaying oscillation is not an attractor'
    class Oscillator:
        def __init__(self, value): self.value=value
        def rhs(self,t,y):
            x,z=y; a=self.value-x*x-z*z
            return np.array([a*x-z, x+a*z])
        def jac(self,t,y):
            x,z=y; a=self.value-x*x-z*z
            return np.array([[a-2*x*x,-1-2*x*z],[1-2*x*z,a-2*z*z]])
    factory=lambda v:Oscillator(np.exp(v))
    orbit=shoot(factory,0.,np.array([1.02,0.]),6.3,deadline=None)
    assert orbit['accepted'] and orbit['stable'], orbit
    assert abs(orbit['period']-2*np.pi)<1e-5, orbit
    assert abs(orbit['transverse_radius']-np.exp(-4*np.pi))<2e-6, orbit
    branch=continue_branch(factory,orbit,'test',1,steps=3,deadline=None)
    assert len(branch['points'])>=3, branch
    for p in branch['points']:
        assert abs(np.linalg.norm(p['y'])-np.exp(p['parameter']/2))<1e-4,p
        assert abs(p['period']-2*np.pi)<1e-4,p
    def bounded_factory(value):
        if value>1 or value<0:raise ValueError('lambda boundary')
        return Oscillator(np.exp(value))
    at_boundary=shoot(bounded_factory,1.,np.array([np.exp(.5),0.]),2*np.pi)
    assert at_boundary['accepted']
    boundary_branch=continue_branch(bounded_factory,at_boundary,'lambda',-1,steps=2)
    assert len(boundary_branch['points'])==3 and boundary_branch['points'][-1]['parameter']<1,boundary_branch
    class FoldOscillator:
        def __init__(self,a):self.a=a
        def rhs(self,t,y):
            x,z=y;q=self.a-(x*x+z*z-1)**2
            return np.array([q*x-z,x+q*z])
        def jac(self,t,y):
            x,z=y;q=self.a-(x*x+z*z-1)**2
            return q*np.eye(2)-4*(x*x+z*z-1)*np.outer(y,y)+np.array([[0,-1],[1,0]])
    fold_initial=shoot(FoldOscillator,.04,np.array([np.sqrt(1.2),0.]),2*np.pi)
    assert fold_initial['accepted'] and fold_initial['stable'],fold_initial
    fold_branch=continue_branch(FoldOscillator,fold_initial,'fold',-1,steps=12,step=.025)
    assert fold_branch['fold_candidates'],fold_branch
    assert any(f['qualified'] for f in fold_branch['fold_candidates']),fold_branch
    return {'control_pass':1, 'jacobian_fd_max_error':max(errors), 'orbit_period_error':abs(orbit['period']-2*np.pi)}

if __name__=='__main__':
    import json
    import os
    from pathlib import Path
    result=check()
    out=Path(os.environ['LOOP_RUN_DIR'])
    payload=dict(metrics=dict(result,label_agreement=1.),state={},cost=0.,tracking_url=None)
    (out/'result.json').write_text(json.dumps(payload))
    (out/'progress.jsonl').write_text(json.dumps(dict(fraction=1.,metrics=result))+'\n')
    print(json.dumps(result))
