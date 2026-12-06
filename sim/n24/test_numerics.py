"""Mathematical controls; run on compute hosts only."""
import numpy as np
from scipy.special import expit, softmax
from sim.n24.numerics import bt_target, fixed, map_jac

def run():
    s=np.array([-.4,.1,.3]); P=expit(s[:,None]-s[None,:])
    for mu in [np.array([.2,.3,.5]),np.array([.7,.2,.1])]:
        r,res=bt_target(P,mu)
        assert res<1e-10
        assert np.max(abs(r-s))<1e-8
    P=.5+np.array([[0,.2,-.2],[-.2,0,.2],[.2,-.2,0]])
    for alg in ['ipo','dpo']:
        x,res=fixed(P,.03,alg)
        assert np.max(abs(x))<1e-9 and res<1e-10
        J=map_jac(P,.03,alg,x,.5)
        rate=max(abs(np.linalg.eigvals(J)))
        mult=1 if alg=='ipo' else 4
        expected=np.sqrt(.5**2+(.5*mult*np.sqrt(3)*.2/(3*.03))**2)
        assert abs(rate-expected)<1e-5,(rate,expected)
        assert rate>1
    return {'control_pass':1.0}
