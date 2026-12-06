"""Fixed-point and gap measurements; all numerical execution belongs on CPU hosts."""
import numpy as np
import mpmath as mp
from scipy.optimize import root, least_squares
from scipy.special import softmax


def double_root(A,tau,e,nu,start):
    n=len(nu); lam=1-e
    def fun(y):
        p=softmax(np.r_[y,0.]); C=(np.diag(p)-np.outer(p,p))[:,:-1]
        v=A@(e*nu+lam*p)
        f=tau*y-(v[:-1]-v[-1])
        M=A@C
        return f,tau*np.eye(n-1)-lam*(M[:-1]-M[-1])
    starts=[start,np.zeros(n-1)] if start is not None else [np.zeros(n-1)]
    best=None
    for s in starts:
        out=root(fun,s,jac=True,tol=1e-11)
        err=np.max(abs(fun(out.x)[0]))
        if best is None or err<best[0]: best=(err,out.x)
        if err<1e-12: return out.x
        out=least_squares(lambda y:fun(y)[0],s,jac=lambda y:fun(y)[1],gtol=1e-14,xtol=1e-14,ftol=1e-14,max_nfev=4000)
        err=np.max(abs(fun(out.x)[0]))
        if err<best[0]: best=(err,out.x)
    return best[1]


def mp_softmax(v):
    z=max(v); a=[mp.exp(x-z) for x in v]; total=mp.fsum(a)
    return [x/total for x in a]


def frozen_gap(p,x,tau,e):
    """Centered log MGF, evaluated without binary64 cancellation."""
    with mp.workdps(60):
        p=[mp.mpf(str(v)) for v in p]; p=[v/mp.fsum(p) for v in p]
        x=[mp.mpf(str(v)) for v in x]; mean=mp.fsum(a*b for a,b in zip(p,x))
        v=[mp.mpf(str(e))*(a-mean)/mp.mpf(str(tau)) for a in x]
        return float(mp.mpf(str(tau))*mp.log(mp.fsum(a*mp.exp(b) for a,b in zip(p,v))))


def solve_cell(A,tau,e,nu,start):
    n=len(nu); y0=double_root(A,tau,e,nu,start)
    with mp.workdps(60):
        t=mp.mpf(str(tau)); ep=mp.mpf(str(e)); lam=1-ep
        aa=mp.matrix([[mp.mpf(str(v)) for v in row] for row in A])
        nv=mp.matrix([mp.mpf(str(v)) for v in nu]); nv=nv/mp.fsum(nv)
        y=mp.matrix([mp.mpf(str(v)) for v in y0])
        def fun(y,jac=False):
            p=mp.matrix(mp_softmax(list(y)+[mp.mpf(0)]))
            v=aa*(ep*nv+lam*p)
            f=mp.matrix([t*y[i]-v[i]+v[n-1] for i in range(n-1)])
            if not jac: return f,p
            C=mp.matrix(n,n-1)
            for i in range(n):
                for j in range(n-1): C[i,j]=p[i]*((1 if i==j else 0)-p[j])
            M=aa*C
            J=mp.matrix([[t*(i==j)-lam*(M[i,j]-M[n-1,j]) for j in range(n-1)] for i in range(n-1)])
            return f,p,J
        iterations=0
        for iterations in range(60):
            f,p,J=fun(y,True); err=max(abs(v) for v in f)
            if err<mp.mpf('1e-45'): break
            step=mp.lu_solve(J,-f); scale=mp.mpf(1)
            for _ in range(50):
                trial=y+scale*step; ft,pt=fun(trial)
                if max(abs(v) for v in ft)<err: y=trial; break
                scale/=2
            else: break
        f,p=fun(y); err=max(abs(v) for v in f)
        success=err<mp.mpf('1e-40')
        h=aa*(p-nv); mean=mp.fsum(p[i]*h[i] for i in range(n))
        x=[h[i]-mean for i in range(n)]
        z=mp.fsum(p[i]*mp.exp(ep*x[i]/t) for i in range(n))
        mgf=t*mp.log(z)
        lp=[v-mp.log(mp.fsum(mp.exp(w) for w in list(y)+[mp.mpf(0)])) for v in list(y)+[mp.mpf(0)]]
        ap=aa*p; v=[ap[i]/t for i in range(n)]; vmax=max(v)
        logz=vmax+mp.log(mp.fsum(mp.exp(w-vmax) for w in v))
        true_gap=t*mp.fsum(p[i]*(lp[i]-v[i]+logz) for i in range(n))
        # Both gap formulas use refined roots. Tiny negative rounding is recorded, not a violation.
        identity_error=abs(true_gap-mgf)
        upper=ep*((p.T*aa*nv)[0]+max(abs(v) for v in h))
        slack=upper-true_gap
        violation=bool(slack < -mp.mpf('1e-35'))
        variance=mp.fsum(p[i]*x[i]**2 for i in range(n))
        spread=max(x)-min(x); maxx=max(x); winner=x.index(maxx)
        pd=np.array([float(v) for v in p]); C=np.diag(pd)-np.outer(pd,pd)
        # Remove the shift direction with an explicit log-ratio coordinate derivative.
        B=A@C[:,:-1]
        J=(1-e)*(B[:-1]-B[-1])/tau-np.eye(n-1)
        result=dict(epsilon=e,success=bool(success),residual=float(err),residual_mp=mp.nstr(err,20),
            regularized_gap_Etau=float(true_gap),gap_mp=mp.nstr(true_gap,30),mgf_gap=float(mgf),identity_error=float(identity_error),
            upper_bound=float(upper),bound_slack=float(slack),upper_violation=violation,
            spread_X=float(spread),variance_X=float(variance),max_X=float(maxx),
            quadratic_approx=float(ep**2*variance/(2*t)),linear_approx=float(ep*maxx),
            scaled_spread=float(ep*spread/t),predicted_epsilon=float(t/spread) if spread>0 else None,
            max_X_log_weight=float(mp.log(p[winner])),min_log_p=float(min(lp)),
            p=pd.tolist(),log_p=[float(v) for v in lp],h=[float(v) for v in h],
            exploitability_E0=float(max(ap)),max_real_eigenvalue=float(max(np.linalg.eigvals(J).real)),
            mp_iterations=iterations)
        return result,np.array([float(v) for v in y])


def summarize_curve(rows,tau,baseline_spread):
    rows.sort(key=lambda r:r['epsilon'])
    eps=np.array([r['epsilon'] for r in rows]); gaps=np.array([r.get('regularized_gap_Etau',np.nan) for r in rows])
    valid=np.array([r['success'] for r in rows]) & (gaps>1e-40) & np.isfinite(gaps)
    slopes=np.full(len(rows),np.nan)
    for i in range(1,len(rows)-1):
        if valid[i-1:i+2].all(): slopes[i]=np.log(gaps[i+1]/gaps[i-1])/np.log(eps[i+1]/eps[i-1])
    for r,s in zip(rows,slopes): r['local_slope']=float(s) if np.isfinite(s) else None
    crossover=None; spread_cross=None; seen_quadratic=False
    for i in range(1,len(rows)-2):
        if np.isfinite(slopes[i]) and slopes[i]>=1.8: seen_quadratic=True
        if seen_quadratic and slopes[i]>=1.5 and slopes[i+1]<=1.5:
            w=(slopes[i]-1.5)/(slopes[i]-slopes[i+1])
            crossover=float(np.exp((1-w)*np.log(eps[i])+w*np.log(eps[i+1])))
            spread_cross=(1-w)*rows[i]['spread_X']+w*rows[i+1]['spread_X']; break
    linear=any(np.isfinite(slopes[i:i+2]).all() and np.all((slopes[i:i+2]>=.8)&(slopes[i:i+2]<=1.2)) for i in range(1,len(rows)-2))
    near=slopes[1:6]; near=near[np.isfinite(near)]
    prediction=tau/spread_cross if spread_cross and spread_cross>1e-30 else None
    ratio=max(crossover/prediction,prediction/crossover) if crossover and prediction else None
    base=tau/baseline_spread if baseline_spread>1e-30 else None
    return dict(crossover_epsilon=crossover,predicted_epsilon_at_crossing=prediction,
        predicted_epsilon_onpolicy=base,crossover_ratio=ratio,
        crossover_ratio_onpolicy=max(crossover/base,base/crossover) if crossover and base else None,
        linear_regime=bool(linear),near_slope=float(np.median(near)) if len(near) else None,
        status='crossed' if crossover else ('right_censored' if valid.all() else 'unresolved_or_zero'),
        valid_cells=int(valid.sum()),expected_cells=len(rows),
        min_local_slope=float(np.nanmin(slopes)) if np.isfinite(slopes).any() else None)
