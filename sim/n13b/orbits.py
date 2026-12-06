"""Independent periodic shooting, Floquet spectra, and pseudo-arclength.
Numerical evidence only. Failed correctors are censored, never bifurcations.
"""
import time
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root
from scipy.sparse import bmat, csr_matrix, kron, eye

class Deadline(RuntimeError): pass

def timed(deadline):
    if deadline is not None and time.monotonic()>deadline: raise Deadline('wall budget')


def flow_map(model,y,T,deadline=None,tight=False):
    d=len(y); z0=np.r_[y,np.eye(d).ravel()]
    def rhs(t,z):
        timed(deadline); J=model.jac(t,z[:d])
        return np.r_[model.rhs(t,z[:d]),(J@z[d:].reshape(d,d)).ravel()]
    def jac(t,z):
        timed(deadline); a=z[:d]; M=z[d:].reshape(d,d); J=model.jac(t,a)
        h=1e-5; E=np.eye(d)
        G=np.column_stack([((model.jac(t,a+h*e)-model.jac(t,a-h*e))@M/(2*h)).ravel() for e in E])
        return bmat([[csr_matrix(J),None],[csr_matrix(G),kron(csr_matrix(J),eye(d))]],format='csc')
    sol=solve_ivp(rhs,(0,T),z0,method='Radau',jac=jac,
                  rtol=2e-11 if tight else 2e-9,atol=2e-13 if tight else 2e-11,
                  t_eval=np.linspace(0,T,129))
    if not sol.success or not np.isfinite(sol.y).all():raise RuntimeError('orbit integration failed: '+sol.message)
    return sol.y[:d,-1],sol.y[d:,-1].reshape(d,d),sol.y[:d].T


def _system(factory,reference,deadline):
    yref=np.array(reference['y']); v=reference['parameter'];T=reference['period']
    phase=factory(v).rhs(0,yref);phase/=max(np.linalg.norm(phase),1e-15)
    cache={}
    def ev(z):
        timed(deadline)
        if 'z' not in cache or not np.array_equal(cache['z'],z):
            if abs(z[-2]-np.log(T))>3 or abs(z[-1]-v)>3:raise ValueError('continuation trust region')
            m=factory(z[-1]);y=z[:-2];period=np.exp(z[-2])
            end,M,hist=flow_map(m,y,period,deadline)
            cache.update(z=z.copy(),end=end,M=M,hist=hist,m=m,T=period)
        return cache
    def fun(z):
        c=ev(z)
        return np.r_[c['end']-z[:-2],np.dot(z[:-2]-yref,phase)]
    def jac(z):
        c=ev(z);h=2e-5;param=z[-1]
        try:
            plus=flow_map(factory(param+h),z[:-2],c['T'],deadline)[0]
            minus=flow_map(factory(param-h),z[:-2],c['T'],deadline)[0]
            derivative=(plus-minus)/(2*h)
        except ValueError as exc:
            if 'lambda boundary' not in str(exc):raise
            # The admissible lambda interval has an endpoint at the on-policy orbit.
            minus=flow_map(factory(param-h),z[:-2],c['T'],deadline)[0]
            derivative=(c['end']-minus)/h
        J=np.zeros((len(yref)+1,len(z)))
        J[:-1,:-2]=c['M']-np.eye(len(yref));J[:-1,-2]=c['T']*c['m'].rhs(c['T'],c['end'])
        J[:-1,-1]=derivative;J[-1,:-2]=phase
        return J
    return fun,jac


def validate(factory,param,y,T,deadline):
    m=factory(param);end,M,hist=flow_map(m,y,T,deadline,tight=True)
    ev=np.linalg.eigvals(M); neutral=int(np.argmin(abs(ev-1)))
    transverse=np.delete(ev,neutral);rho=float(max(abs(transverse),default=0.))
    amplitude=float(np.linalg.norm(np.ptp(hist,axis=0)))
    residual=float(np.linalg.norm(end-y,ord=np.inf))
    neutral_error=float(abs(ev[neutral]-1))
    accepted=bool(residual<1e-7*(1+np.linalg.norm(y)) and amplitude>1e-5 and neutral_error<.003)
    return dict(accepted=accepted,stable=bool(accepted and rho<1-1e-5),parameter=float(param),y=np.asarray(y).tolist(),
        period=float(T),closure_residual=residual,state_amplitude=amplitude,neutral_error=neutral_error,
        transverse_radius=rho,floquet_real=ev.real.tolist(),floquet_imag=ev.imag.tolist(),
        orbit_states=hist.tolist())


def shoot(factory,param,y,T,deadline=None):
    if T is None or T<=0: return {'accepted':False,'reason':'no period estimate'}
    reference=dict(y=np.asarray(y).tolist(),period=T,parameter=param)
    fun,jac=_system(factory,reference,deadline)
    z0=np.r_[y,np.log(T)]
    def f(z):return fun(np.r_[z,param])
    # Fixed-parameter shooting does not need the parameter-sensitivity column.
    def j(z):
        m=factory(param);end,M,hist=flow_map(m,z[:-1],np.exp(z[-1]),deadline)
        phase=m.rhs(0,np.asarray(y));phase/=max(np.linalg.norm(phase),1e-15)
        return np.vstack((np.column_stack((M-np.eye(len(y)),np.exp(z[-1])*m.rhs(0,end))),np.r_[phase,0]))
    try:
        sol=root(f,z0,jac=j,method='hybr',options={'xtol':1e-9,'maxfev':60})
        residual=float(np.max(abs(f(sol.x))))
        if residual>1e-7:return dict(accepted=False,reason='shooting residual',residual=residual)
        result=validate(factory,param,sol.x[:-1],np.exp(sol.x[-1]),deadline)
        result['root_success']=bool(sol.success)
        result['seed_relative_shift']=float(np.linalg.norm(sol.x[:-1]-y)/max(result['state_amplitude'],1e-8))
        result['period_seed_ratio']=float(result['period']/T)
        if result['seed_relative_shift']>.25 or not .8<result['period_seed_ratio']<1.2:
            result['accepted']=False;result['stable']=False;result['reason']='shooting changed orbit beyond seed neighborhood'
        return result
    except (Deadline,RuntimeError,ValueError,FloatingPointError) as exc:
        return dict(accepted=False,reason=str(exc))


def continue_branch(factory,initial,name,direction,steps=16,deadline=None,step=.025):
    points=[{k:v for k,v in initial.items() if k!='orbit_states'}];reason='steps reached';folds=[]
    current=initial; previous_tangent=None
    for k in range(steps):
        try:
            timed(deadline);fun,jac=_system(factory,current,deadline)
            z=np.r_[current['y'],np.log(current['period']),current['parameter']]
            J=jac(z);_,_,V=np.linalg.svd(J,full_matrices=True); tangent=V[-1]
            if previous_tangent is None:
                tangent*=direction*np.sign(tangent[-1] or 1)
            elif tangent@previous_tangent<0:tangent=-tangent
            ds=step
            accepted=None
            for retry in range(4):
                predictor=z+ds*tangent
                def f(v):return np.r_[fun(v),np.dot(v-predictor,tangent)]
                def j(v):return np.vstack([jac(v),tangent])
                sol=root(f,predictor,jac=j,options={'xtol':2e-8,'maxfev':50})
                if np.max(abs(f(sol.x)))<1e-7:
                    trial=validate(factory,sol.x[-1],sol.x[:-2],np.exp(sol.x[-2]),deadline)
                    if trial['accepted']:accepted=trial;break
                ds/=2
            if accepted is None:reason='corrector failed (censored)';break
            if previous_tangent is not None and tangent[-1]*previous_tangent[-1]<0:
                ev=np.array(accepted['floquet_real'])+1j*np.array(accepted['floquet_imag'])
                transverse=np.delete(ev,int(np.argmin(abs(ev-1))))
                near_one=float(min(abs(transverse-1),default=float('inf')))
                close_spectra=[]
                for pt in points[-3:]+[accepted]:
                    e=np.array(pt['floquet_real'])+1j*np.array(pt['floquet_imag'])
                    e=np.delete(e,int(np.argmin(abs(e-1))))
                    close_spectra.append(e[np.argmin(abs(e-1))])
                bracket=any(abs(a.imag)<.05 and abs(b.imag)<.05 and (a.real-1)*(b.real-1)<0
                    for a,b in zip(close_spectra[:-1],close_spectra[1:]))
                folds.append(dict(index=len(points),parameter=accepted['parameter'],type='parameter turning point candidate',
                    extra_unit_multiplier_distance=near_one,extra_unit_multiplier_bracket=bool(bracket),
                    qualified=bool((near_one<.05 or bracket) and abs(tangent[-1])>1e-4 and abs(previous_tangent[-1])>1e-4)))
            points.append({k:v for k,v in accepted.items() if k!='orbit_states'})
            current=accepted;previous_tangent=tangent
        except (Deadline,RuntimeError,ValueError,FloatingPointError) as exc:
            reason=str(exc)+' (censored)';break
    return dict(parameter_name=name,direction=direction,points=points,fold_candidates=folds,end_reason=reason)
