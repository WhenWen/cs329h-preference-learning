"""C4 local stability and finite-reward-speed averaging on a frozen matrix."""
import argparse,gzip,json,os,time,traceback,signal
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.special import softmax
from scipy.integrate import solve_ivp
from sim.n16b import driver as d

TAUS=(.05,.1,.3)
LAMS=(0.,.25,.5,.75,1.)
STATE=('exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa')


def augmented(P,tau):
    model=d.flow.Model(P,tau,1.);n=len(P);I=np.eye(n)
    def rhs(t,z,alpha):
        r,x,m=z[:n],z[n:2*n],z[2*n:]
        v=r/tau
        return np.r_[-alpha*model.grad(r,m),v-v.mean()-x,(softmax(x)-m)/(1+t)]
    def jac(t,z,alpha):
        r,x,m=z[:n],z[n:2*n],z[2*n:];p=softmax(x);J=np.zeros((3*n,3*n))
        J[:n,:n]=-alpha*model.H(r,m);J[:n,2*n:]=-alpha*model.Dmu_g(r,m)
        J[n:2*n,:n]=(I-1/n)/tau;J[n:2*n,n:2*n]=-I
        J[2*n:,n:2*n]=(np.diag(p)-np.outer(p,p))/(1+t);J[2*n:,2*n:]=-I/(1+t)
        return J
    return model,rhs,jac


def average(task):
    P=np.asarray(task['P']);x=np.asarray(task['x']);n=len(x);tau=task['tau'];alpha=task['alpha'];fp=softmax(x)
    model,f,j=augmented(P,tau);zstar=np.r_[tau*x,x]
    z=zstar+task['size']*d.flow.unit_direction(n,2*n);z=np.r_[z,softmax(z[n:])]
    deadline=time.monotonic()+task['cell_seconds'];trace=[];converged=False;previous=False;tend=0.;error=None
    def rhs(t,v):
        if time.monotonic()>deadline:raise TimeoutError('per-cell runtime cap')
        return f(t,v,alpha)
    for lo,hi in zip([0.,1e2,1e3,1e4,1e5,1e6,1e7,1e8],[1e2,1e3,1e4,1e5,1e6,1e7,1e8,1e9]):
        try:
            sol=solve_ivp(rhs,(lo,hi),z,method='LSODA',jac=lambda t,v:j(t,v,alpha),rtol=1e-10,atol=1e-13,
                          t_eval=np.linspace(lo,hi,101)[1:])
            if not sol.success:raise RuntimeError(sol.message)
            z=sol.y[:,-1];tend=hi;m=sol.y[2*n:,:].T
            if m.min() < -1e-10 or np.max(abs(m.sum(1)-1))>1e-8:raise RuntimeError('averaging mixture left simplex')
            dist=float(abs(m[-1]-fp).sum());amp=float(np.ptp(m[-21:],axis=0).max())
            good=dist<1e-7 and amp<1e-7
            trace.append(dict(t=hi,m=m[-1].tolist(),p=softmax(z[n:2*n]).tolist(),l1_m_dBT=dist,amplitude_m=amp))
            if good and previous:converged=True;break
            previous=good
        except Exception as e:error=repr(e);break
    m=z[2*n:];p=softmax(z[n:2*n])
    return dict(task,label='converged' if converged else 'unresolved',resolved=converged,agree=converged,
                theory='stable',theory_scope='finite-speed averaging prediction; not a global T5 guarantee',observable='m',
                max_real_eigenvalue=None,horizon=1e9,t_end=tend,solver='LSODA',error=error,
                p_end=p,m_end=m,r_end=z[:n],x_end=z[n:2*n],l1_m_dBT=float(abs(m-fp).sum()),l1_p_dBT=float(abs(p-fp).sum()),
                oscillation_amplitude=trace[-1]['amplitude_m'] if trace else None,exploitability_E0=model.E0(m),
                regularized_gap_Etau=model.Etau(m),checkpoints=trace)


def timeout_handler(signum,frame):
    raise TimeoutError('whole-cell wall limit')


def run_task(task):
    signal.signal(signal.SIGALRM,timeout_handler)
    signal.setitimer(signal.ITIMER_REAL,task['cell_seconds']+5)
    try:
        if task['kind']=='finite_average':return average(task)
        if 'n11' in task.get('sources',[]) and task['lam']==1.:
            from sim.r3.run_r3v2 import classify_tt
            from sim.r3.dyn import Model
            c=classify_tt(Model(np.array(task['P'])),np.array(task['x']),task['tau'],task['alpha'])
            if c['jclass']=='stable-slow':
                return dict(task,label='stable-slow',theory='stable',resolved=False,agree=False,
                            max_real_eigenvalue=c['re_lam'],analytic_classification=c,observable='p',
                            note='Analytic negative off-support rate; required horizon exceeds 1e9; untested')
        r=d.trajectory(task)[0]
        # Reaching a finite horizon without convergence is not a resolved fate.
        if r['label']=='not_converged':r.update(resolved=False,agree=False,label='unresolved')
        r['observable']='p';return r
    except Exception:
        return dict(task,label='solver_fail',resolved=False,agree=False,error=traceback.format_exc())
    finally:signal.setitimer(signal.ITIMER_REAL,0)


def score(rows):
    rr=[r for r in rows if r.get('start')=='small'];resolved=[r for r in rr if r.get('resolved')]
    good=sum(bool(r.get('agree')) for r in rr)
    return dict(label_agreement=good/len(rr) if rr else None,pooled_resolved_only_agreement=good/len(resolved) if resolved else None,
                cells_small=len(rr),cells_resolved=len(resolved),cells_agree=good,cells_unresolved=len(rr)-len(resolved))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--matrix',type=int,required=True);ap.add_argument('--tau-index',type=int,required=True)
    ap.add_argument('--panel',choices=['flow','average'],default='flow');ap.add_argument('--workers',type=int,default=64);ap.add_argument('--cell-seconds',type=float,default=90.);a=ap.parse_args()
    started=time.monotonic();out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    with gzip.open('sim/n23/data/production.json.gz','rt') as f:manifest=json.load(f)
    rec=manifest['matrices'][a.matrix];P=np.array(rec['P']);tau=TAUS[a.tau_index];tasks=[];rows=[];fps=[]
    reuse=rec.get('reuse',{});d.progress(out,0,source_matrix=a.matrix)
    for lam in (LAMS if a.panel=='flow' else (1.,)):
        try:
            signal.signal(signal.SIGALRM,timeout_handler);signal.setitimer(signal.ITIMER_REAL,45.)
            x,res=d.fixed_point(P,tau,lam,'dpo');fp=dict(lam=lam,x=x,residual=res,ok=True)
        except Exception as e:x=None;fp=dict(lam=lam,ok=False,error=repr(e))
        finally:signal.setitimer(signal.ITIMER_REAL,0)
        fps.append(fp)
        for kind in (['flow'] if a.panel=='flow' else ['finite_average']):
            for ai,alpha in enumerate(d.ALPHAS):
                for start,size in [('small',1e-3),('large',1.)]:
                    key=f'{a.tau_index}|{lam}|{ai}|{start}|{kind}'
                    task=dict(matrix=a.matrix,matrix_sha256=rec['matrix_sha256'],sources=rec['sources'],P=P,x=x,tau=tau,lam=lam,alpha=float(alpha),
                              start=start,size=size,kind=kind,algo='dpo',cell_seconds=a.cell_seconds,cell_key=key,horizon_multiplier=20.)
                    if key in reuse:rows.append(dict(reuse[key],matrix=a.matrix,cell_key=key,reused=True));continue
                    if x is None:rows.append(dict(task,label='fixed_point_failure',resolved=False,agree=False));continue
                    tasks.append(task)
    d.write(out/'fixed-points.json',fps)
    with (out/'cells.jsonl').open('w') as f:
        def save(r):
            f.write(json.dumps(d.clean(d.stripped(r)),allow_nan=False)+'\n');f.flush()
        for r in rows:save(r)
        with ProcessPoolExecutor(a.workers) as pool:
            futures=[pool.submit(run_task,t) for t in tasks]
            for i,future in enumerate(as_completed(futures)):
                r=future.result();rows.append(r);save(r);d.progress(out,(i+1)/max(1,len(tasks)),**score(rows))
    if not rows:raise RuntimeError('No scientific cells')
    metrics=score(rows);state={}
    for k in STATE:
        vals=[float(r[k]) for r in rows if r.get(k) is not None and np.isfinite(r[k])]
        state[k]=float(np.median(vals)) if vals else None
    state['cyclic_share_kappa']=rec['cyclic_share_kappa']
    state.update(matrix=rec['identity'],sources=rec['sources'],matrix_sha256=rec['matrix_sha256'],tau=tau)
    d.write(out/'result.json',dict(metrics=metrics,state=state,cost=8*(time.monotonic()-started)/3600,tracking_url=''))
    d.progress(out,1,**metrics)
if __name__=='__main__':main()
