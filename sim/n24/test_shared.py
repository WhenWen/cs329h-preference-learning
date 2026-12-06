"""Independent finite differences for the implemented shared update, on hosts."""
import numpy as np
from scipy.special import expit
from sim.n24.shared import evaluate

def run():
    rng=np.random.default_rng(1);F=rng.normal(size=(9,3));slices=[slice(0,3),slice(3,6),slice(6,9)]
    for s in slices:F[s]-=F[s].mean(0)
    Q=np.linalg.qr(F)[0];w=np.array([.1,-.2,.15]);bs=np.array([.5,1,.5]);taus=np.array([.2,.3,.4])
    cycle=np.array([[.5,.7,.3],[.3,.5,.7],[.7,.3,.5]]);s=np.array([-.3,.1,.2]);Ps=[cycle,expit(s[:,None]-s[None,:]),cycle]
    errors={}
    for alg in ['ipo','dpo']:
        ev=evaluate(w,Q,slices,Ps,taus,bs,alg);eps=1e-5
        fd=np.column_stack([(evaluate(w+eps*np.eye(3)[i],Q,slices,Ps,taus,bs,alg)[0]-evaluate(w-eps*np.eye(3)[i],Q,slices,Ps,taus,bs,alg)[0])/(2*eps) for i in range(3)])
        error=float(np.max(abs(fd-ev[1])));assert error<1e-6,(alg,error);errors[alg]=error
    return {'shared_jacobian_control_pass':1.,'shared_jacobian_fd_error':max(errors.values())}
