"""Exact equations for the frozen-LM shared linear scoring head.

All callers run on compute hosts. The kernel Q Q.T couples candidate outputs
across prompts; its representable subspace has dimension at most 64.
"""
import numpy as np
from scipy.linalg import block_diag,null_space
from scipy.optimize import root,least_squares
from scipy.special import softmax,expit
from sim.n24.numerics import bt_target,map_jac

def make_design(features,rows):
    flat=[];slices=[];offset=0
    for i,row in enumerate(rows):
        n=len(row['P']);a=features[i,:n].astype(float)
        a=(a-a.mean(-1,keepdims=True))/np.sqrt(a.var(-1,keepdims=True)+1e-5)
        flat.append(a);slices.append(slice(offset,offset+n));offset+=n
    f=np.concatenate(flat);rng=np.random.default_rng(0);projection=rng.normal(size=(f.shape[1],64))/np.sqrt(f.shape[1]);f=f@projection
    for s in slices:f[s]-=f[s].mean(0)
    Q,R=np.linalg.qr(f,mode='reduced')
    if min(abs(np.diag(R)))<1e-8:raise RuntimeError('Rank deficient fixed representation')
    if np.max(abs(Q.T@Q-np.eye(64)))>1e-10:raise RuntimeError('Whitening failed')
    return Q,slices,projection,R

def blocks(rows,algorithm):
    return [np.array(r['P']) for r in rows],np.array([r['configs'][algorithm]['tau'] for r in rows]),np.array([r['configs'][algorithm]['b'] for r in rows])

def response(P,mu,tau,algorithm):
    n=len(mu);center=np.eye(n)-np.ones((n,n))/n
    if algorithm=='ipo':return center@(P-.5)@mu/tau,center@(P-.5)/tau
    r,res=bt_target(P,mu);S=expit(r[:,None]-r[None,:]);W=S*(1-S);L=np.diag(W@mu)-W*mu[None,:]
    H=-np.linalg.solve(L+np.ones((n,n))/n,S-P)/tau
    return r/tau,center@H

def evaluate(w,Q,slices,Ps,taus,bs,algorithm):
    x=Q@w;target=np.zeros_like(x);D=np.zeros((len(x),len(x)));H=np.zeros_like(D);C=np.zeros_like(D)
    for s,P,tau in zip(slices,Ps,taus):
        p=softmax(x[s]);z,h=response(P,p,tau,algorithm);c=np.diag(p)-np.outer(p,p)
        target[s]=z;D[s,s]=h@c;H[s,s]=h;C[s,s]=c
    b=np.concatenate([np.full(s.stop-s.start,v) for s,v in zip(slices,bs)])
    f=Q.T@(b*(target-x));J=Q.T@(b[:,None]*(D-np.eye(len(x))))@Q
    return f,J,target,D,H,C,b

def solve_network(Q,slices,Ps,taus,bs,algorithm):
    w=np.zeros(Q.shape[1]);history=[]
    for scale in np.geomspace(10.,1.,7):
        cache={}
        def get(z):
            if 'x' not in cache or not np.array_equal(cache['x'],z):
                cache['x']=z.copy();cache['v']=evaluate(z,Q,slices,Ps,taus*scale,bs,algorithm)
            return cache['v']
        sol=root(lambda z:get(z)[0],w,jac=lambda z:get(z)[1],tol=1e-10)
        if not np.isfinite(sol.x).all() or np.max(abs(get(sol.x)[0]))>1e-8:
            sol=least_squares(lambda z:get(z)[0],w,jac=lambda z:get(z)[1],xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=300)
        w=sol.x;res=float(np.max(abs(get(w)[0])));history.append({'temperature_scale':float(scale),'residual':res})
        print(f'network fixed point {algorithm} scale={scale:.4g} residual={res:.3g}',flush=True)
        if res>1e-8:raise RuntimeError(f'Neural fixed point did not qualify at scale {scale}: {res}')
    return w,evaluate(w,Q,slices,Ps,taus,bs,algorithm),history

def linearizations(Q,slices,ev):
    f,J,target,D,H,C,b=ev;I=np.eye(Q.shape[1]);J_on=I+J
    U=block_diag(*[null_space(np.ones((1,s.stop-s.start))) for s in slices])
    T=Q.T@(b[:,None]*Q);fast=I-T;coupling=Q.T@(b[:,None]*H)@U;prob=U.T@C@Q
    slow=prob@np.linalg.solve(T,coupling)-np.eye(U.shape[1])
    eig,v=np.linalg.eig(J_on);idx=int(np.argmax(abs(eig)));mode=Q@v[:,idx]
    participation=np.array([np.linalg.norm(mode[s])**2 for s in slices]);participation/=participation.sum()
    kernel=Q@Q.T;norms=np.array([[np.linalg.norm(kernel[a,c],'fro') for c in slices] for a in slices])
    augmented={}
    for t in [0,99,1999]:
        h=1/(t+2);A=np.block([[fast,coupling],[h*prob@fast,(1-h)*np.eye(U.shape[1])+h*prob@coupling]])
        augmented[str(t)]={'spectral_radius':float(max(abs(np.linalg.eigvals(A)))),'step_size':h}
    summary={'onpolicy_spectral_radius':float(max(abs(eig))),'onpolicy_max_real_eigenvalue':float(max(eig.real)),'average_fast_spectral_radius':float(max(abs(np.linalg.eigvals(fast)))),'average_slow_max_real_eigenvalue':float(max(np.linalg.eigvals(slow).real)),'augmented_frozen_time':augmented,'fixed_point_update_residual':float(np.max(abs(f))),'cross_prompt_ntk_frobenius':float(np.sqrt(np.sum(norms**2)-np.sum(np.diag(norms)**2))),'within_prompt_ntk_frobenius':float(np.linalg.norm(np.diag(norms))),'dimension':Q.shape[1]}
    return summary,{'network_onpolicy_jacobian':J_on,'network_average_fast_jacobian':fast,'network_average_slow_generator':slow,'ntk_block_frobenius':norms,'leading_mode_prompt_participation':participation,'kernel':kernel}

def tabular_average_rates(rows,algorithm):
    rates=[]
    for row in rows:
        P=np.array(row['P']);cfg=row['configs'][algorithm];p=softmax(cfg['x_star']);n=len(p);U=null_space(np.ones((1,n)));_,H=response(P,p,cfg['tau'],algorithm);C=np.diag(p)-np.outer(p,p)
        rates.append(float(max(np.linalg.eigvals(U.T@C@H@U-np.eye(n-1)).real)))
    return rates


def tabular_spectra(rows,algorithm):
    spectra=[]
    for row in rows:
        cfg=row['configs'][algorithm];P=np.array(row['P']);x=np.array(cfg['x_star'])
        eig=np.linalg.eigvals(map_jac(P,cfg['tau'],algorithm,x,1.));beta=float(max(abs(eig.imag)))
        real_error=float(max(abs(eig.real)));bcrit=2/(1+beta**2);radius=float(max(abs(1-cfg['b']+cfg['b']*eig)))
        spectra.append({'beta_max':beta,'b_critical_law':bcrit,'derivative_real_part_error':real_error,'law_qualified':real_error<1e-6,'actual_map_spectral_radius':radius})
    return spectra
