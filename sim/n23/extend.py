"""State-preserving continuation of unresolved n23 cells, compute hosts only."""
import argparse,gzip,hashlib,json,os,signal,time,traceback,multiprocessing,faulthandler
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.integrate import LSODA,Radau
from scipy.special import softmax
from sim.n16b import driver as d
from sim.n23.dynamics import augmented,score,STATE,timeout_handler
from sim.n23.extension_inventory import disposition
from sim.n23.prepare import fetch


def extend(row,rec,cell_seconds=600.,max_time=1e9,max_steps=None):
    if disposition(row)!='extend':raise ValueError('Ineligible parent: '+disposition(row))
    if row.get('matrix_sha256')!=rec['matrix_sha256']:raise ValueError('Matrix hash mismatch')
    r=dict(row,parent_label=row.get('label'),parent_t_end=row.get('t_end'),extension=True,
           resolved=False,agree=False,label='unresolved',error=None,oscillation_amplitude=None,cyclic_share_kappa=rec['cyclic_share_kappa'])
    start=time.monotonic();deadline=start+cell_seconds;signal.signal(signal.SIGALRM,timeout_handler)
    signal.setitimer(signal.ITIMER_REAL,cell_seconds+2)
    z=None;t=0.;steps=0;checkpoints=list(row.get('checkpoints',[]));n=len(rec['P']);avg=row['kind']=='finite_average'
    try:
        P=np.array(rec['P']);tau=row['tau'];alpha=row['alpha'];lam=row['lam'];size=row['size']
        x,fpres=d.fixed_point(P,tau,lam,'dpo');fp=softmax(x);zstar=np.r_[tau*x,x];U=np.eye(n)-1/n
        model=d.flow.Model(P,tau,lam)
        if avg:
            model,f,j=augmented(P,tau);rhs=lambda tt,zz:f(tt,zz,alpha);jac=lambda tt,zz:j(tt,zz,alpha)
            r.update(theory='stable',observable='m',theory_scope='finite-speed averaging prediction; not a global T5 guarantee')
        else:
            rhs=lambda tt,zz:model.flow_rhs(zz,alpha);jac=lambda tt,zz:model.flow_jac_full(zz,alpha)
            J=d.flow_jacobian(model,x,alpha)
            # Reuse qualified parent spectrum; missing spectra are computed with the original precision rule.
            if row.get('max_real_eigenvalue') is not None and row.get('jacobian_norm') is not None:
                rate=row['max_real_eigenvalue'];pred=row.get('theory','sign-unresolved');prec=row.get('precision_bits')
            else:rate,pred,prec=d.spectrum(J,lambda:d.mp_flow(model,x,alpha))
            r.update(max_real_eigenvalue=rate,jacobian_norm=float(np.linalg.norm(J,2)),theory=pred,precision_bits=prec,
                     required_horizon=30/max(abs(rate),1e-300),analytic_slow_rate=rate,observable='p')
        keys=['r_end','x_end']+(['m_end'] if avg else [])
        saved=all(row.get(k) is not None and len(row[k])==n and np.isfinite(row[k]).all() for k in keys)
        if saved:
            z=np.concatenate([row[k] for k in keys]);t=float(row.get('t_end',0.))
        else:
            z=zstar+size*d.flow.unit_direction(n,2*n)
            if avg:z=np.r_[z,softmax(z[n:])]
            checkpoints=[]
        r.update(continuation_start_t=t,restarted_without_checkpoint=not saved,fixed_point_residual=fpres,horizon=max_time,
                 restart_reason='Original numerical failure saved no full state' if not saved else None)
        if max_time<=t:raise ValueError('Extension must increase absolute time')
        convtol=1e-9*max(1.,float(max(abs(x))))
        def dev(zz):
            q=zz[:2*n]-zstar
            return float(np.linalg.norm(np.r_[U@q[:n],U@q[n:]]))
        decades=[100.,1e3,1e4,1e5,1e6,1e7,1e8,1e9]
        previous=bool(avg and checkpoints and checkpoints[-1]['t']==t and t in decades and checkpoints[-1].get('full_decade',True) and checkpoints[-1]['l1_m_dBT']<1e-7 and checkpoints[-1].get('amplitude_m') is not None and checkpoints[-1]['amplitude_m']<1e-7)
        boundaries=sorted(set([v for v in [100.,1e3,1e4,1e5,1e6,1e7,1e8,1e9] if t<v<max_time]+[max_time]))
        for hi in boundaries:
            lo=t;sample_times=np.linspace(lo+.8*(hi-lo),hi,101);samples=[];si=0
            for method,cls in [('LSODA',LSODA),('Radau',Radau)]:
                try:
                    solver=cls(rhs,t,z,hi,jac=jac,rtol=1e-10,atol=1e-13)
                    while solver.status=='running':
                        if time.monotonic()>deadline:raise TimeoutError('extension cell wall cap')
                        message=solver.step()
                        if solver.status=='failed':raise RuntimeError(message)
                        z=solver.y.copy();t=float(solver.t);steps+=1
                        if not np.isfinite(z).all():raise RuntimeError('nonfinite state')
                        if si<len(sample_times) and t>=sample_times[si]:
                            dense=solver.dense_output()
                            while si<len(sample_times) and sample_times[si]<=t:
                                zz=dense(sample_times[si]);samples.append(zz[2*n:] if avg else softmax(zz[n:]));si+=1
                        r['solver']=method
                        if not avg:
                            distance=dev(z);r['final_deviation']=distance
                            if distance<convtol:
                                r.update(label='converged',nonlinear_fate='fixed_point',resolved=r['theory']!='sign-unresolved')
                                r['agree']=r['resolved'] and r['theory']=='stable';break
                            if size==1e-3 and r['theory']=='unstable' and distance>=100*size:
                                r.update(label='local_growth',nonlinear_fate='local_growth_only',grew100=True,resolved=True,agree=True);break
                        if max_steps is not None and steps>=max_steps:raise TimeoutError('control step cap')
                    break
                except TimeoutError:raise
                except Exception as exc:
                    if method=='Radau':raise
                    r['lsoda_error']=repr(exc)
                    # Continue at the last accepted state, never replay the prefix.
            if not avg and r['label'] in ['converged','local_growth']:break
            amp=float(np.ptp(np.asarray(samples),axis=0).max()) if len(samples)>1 else None
            r['oscillation_amplitude']=amp
            if avg:
                m=z[2*n:]
                if m.min() < -1e-10 or abs(m.sum()-1)>1e-8:raise RuntimeError('mixture left simplex')
                dist=float(abs(m-fp).sum());good=dist<1e-7 and amp is not None and amp<1e-7
                # Only full decade checkpoints at >=100 certify the original averaging criterion.
                is_decade=hi in decades and lo<=(0. if hi==100. else hi/10)
                checkpoints.append(dict(t=hi,m=m.tolist(),p=softmax(z[n:2*n]).tolist(),l1_m_dBT=dist,amplitude_m=amp,full_decade=is_decade))
                if is_decade and good and previous:r.update(label='converged',resolved=True,agree=True);break
                previous=is_decade and good
            if time.monotonic()>deadline:raise TimeoutError('extension cell wall cap')
    except Exception as exc:
        r.update(error=repr(exc),extension_traceback=traceback.format_exc(),resolved=False,agree=False,label='unresolved')
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    r.update(t_end=t,accepted_steps=steps,wall_seconds=time.monotonic()-start,checkpoints=checkpoints)
    if z is not None:
        p=softmax(z[n:2*n]);r.update(r_end=z[:n],x_end=z[n:2*n],p_end=p)
        observable=z[2*n:] if avg else p
        r.update(exploitability_E0=model.E0(observable),regularized_gap_Etau=model.Etau(observable))
        if avg:r.update(m_end=observable,l1_m_dBT=float(abs(observable-fp).sum()),l1_p_dBT=float(abs(p-fp).sum()))
    if not r['resolved']:
        r['unresolved_reason']='horizon_cap' if t>=1e9 else ('theory_sign_unqualified' if r.get('label')=='converged' else 'runtime_or_finite_horizon')
    return d.clean(r)


def resource_snapshot():
    evidence={}
    for name in ['memory.events','memory.peak','memory.max','pids.events','pids.max']:
        path=Path('/sys/fs/cgroup')/name
        try:evidence[name]=path.read_text()
        except OSError as exc:evidence[name]=repr(exc)
    return evidence


def worker_extend(row,rec,cell_seconds):
    faulthandler.enable()
    out=Path(os.environ['LOOP_RUN_DIR'])
    event=dict(pid=os.getpid(),matrix=row['matrix'],cell_key=row['cell_key'],event='start',time=time.time())
    with (out/'worker-events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
    result=extend(row,rec,cell_seconds)
    event.update(event='finish',time=time.time())
    with (out/'worker-events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inventory-store',required=True);ap.add_argument('--shard',required=True)
    ap.add_argument('--sha256',required=True);ap.add_argument('--workers',type=int,default=64);ap.add_argument('--cell-seconds',type=float,default=600.);ap.add_argument('--start-method',choices=['fork','spawn'],default='fork');a=ap.parse_args()
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    raw=fetch(a.inventory_store.rstrip('/')+'/keep/run/'+a.shard)
    assert hashlib.sha256(raw).hexdigest()==a.sha256,'Inventory shard changed'
    tasks=json.loads(gzip.decompress(raw));assert 0<len(tasks)<=64
    with gzip.open('sim/n23/data/production.json.gz','rt') as f:matrices=json.load(f)['matrices']
    assert len({(r['matrix'],r['cell_key']) for r in tasks})==len(tasks)
    rows=[];d.progress(out,0,extension_cells=len(tasks))
    d.write(out/'resources-before.json',resource_snapshot())
    with (out/'cells.jsonl').open('w') as output:
        with ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context(a.start_method)) as pool:
            futures={pool.submit(worker_extend,r,matrices[r['matrix']],a.cell_seconds):r for r in tasks}
            for future in as_completed(futures):
                try:row=future.result()
                except BaseException:
                    # Executor cleanup may already have signalled siblings: these are
                    # observed exits, not automatically the original death signal.
                    evidence=dict(resources=resource_snapshot(),processes=[dict(pid=p.pid,exitcode=p.exitcode,alive=p.is_alive()) for p in (pool._processes or {}).values()],note='May include pool cleanup signals; join worker-events by PID for cells')
                    d.write(out/'worker-failure.json',evidence)
                    raise
                rows.append(row);output.write(json.dumps(row,allow_nan=False)+'\n');output.flush()
                d.progress(out,len(rows)/len(tasks),**score(rows),extension_cells_completed=len(rows))
    state={}
    for k in STATE:
        vals=[r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])]
        state[k]=float(np.median(vals)) if vals else None
    metrics=dict(**score(rows),extension_cells=len(rows),newly_resolved_all_starts=sum(r['resolved'] for r in rows))
    d.write(out/'result.json',dict(metrics=metrics,state=state,cost=8*(time.monotonic()-started)/3600,tracking_url=''))
if __name__=='__main__':main()
