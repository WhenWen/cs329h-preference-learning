"""Rerun only unresolved n16b cells; retain original records and fixed denominators."""
import argparse, concurrent.futures, json, os, time, traceback
from pathlib import Path
import numpy as np
from scipy.integrate import LSODA, Radau
from scipy.special import softmax
from sim.n16b import driver as d
from sim.n16b.final_read import read_blob,stats


def flow_cell(task,old,max_seconds=180.):
    P,tau,lam=d.common_task(task);x=np.asarray(task['x']);n=len(x);alpha=task['alpha'];size=task['size']
    m=d.flow.Model(P,tau,lam);star=np.r_[tau*x,x];start=star+size*d.flow.unit_direction(n,2*n)
    if old.get('max_real_eigenvalue') is None or old.get('theory') is None:
        J=d.flow_jacobian(m,x,alpha)
        try:
            rate,pred,prec=d.spectrum(J,lambda:d.mp_flow(m,x,alpha,dps=160))
        except Exception:
            return dict(old,agree=False,resolved=False,label='spectrum_unresolved',recovery_error=traceback.format_exc())
        old=dict(old,max_real_eigenvalue=rate,theory=pred,precision_bits=531 if prec==266 else prec,jacobian_norm=float(np.linalg.norm(J,2)))
    target=float(old.get('required_horizon') or max(100.,30/max(abs(old['max_real_eigenvalue']),1e-300)))
    T=min(target,1e9); pred=old['theory']; convtol=1e-9*max(1,float(max(abs(x))))
    def dev(z):
        q=(z-star).reshape(2,n);q=q-q.mean(1,keepdims=True);return float(np.linalg.norm(q))
    t0=time.monotonic();cap=min(60.,max_seconds);speed=None;pilot=False;end=start.copy();at=0.;grew=False;tail=[]
    origin=star if task.get('deviation_coordinates') else np.zeros_like(star)
    def rhs(t,z):
        if time.monotonic()-t0>cap:raise TimeoutError('recovery wall cap')
        return m.flow_rhs(z+origin,alpha)
    def jac(t,z):return m.flow_jac_full(z+origin,alpha)
    label='unresolved';method='LSODA';error=None
    methods=[('Radau',Radau),('LSODA',LSODA)] if task.get('prefer_radau') else [('LSODA',LSODA),('Radau',Radau)]
    for method,klass in methods:
        try:
            solver=klass(rhs,0.,start-origin,T,jac=jac,rtol=task.get('rtol',1e-10),atol=task.get('atol',1e-13))
            sample_times=np.linspace(.8*T,T,1001);j=0
            while solver.status=='running':
                solver.step()
                if solver.status=='failed':raise RuntimeError('stepper failed')
                at=float(solver.t);end=solver.y.copy()+origin;elapsed=time.monotonic()-t0
                if not pilot and elapsed>=2 and at>0:
                    speed=at/elapsed;cap=min(max_seconds,max(60.,1.5*T/speed));pilot=True
                while j<len(sample_times) and sample_times[j]<=at:
                    if sample_times[j]>=solver.t_old:tail.append(softmax((solver.dense_output()(sample_times[j])+origin)[n:]))
                    j+=1
                distance=dev(end);grew=grew or distance>=100*size
                if distance<convtol:label='converged';break
                if grew and task['start']=='small' and pred=='unstable':label='local_growth';break
            else:label='not_converged' if target<=1e9 else 'slow'
            break
        except TimeoutError as e:label='timeout';error=str(e);break
        except Exception as e:error=str(e);label='solver_fail'
    resolved=pred!='sign-unresolved' and label in ('converged','local_growth','not_converged')
    agree=resolved and ((pred=='stable' and label=='converged') or (pred=='unstable' and (grew or label=='not_converged')))
    p=softmax(end[n:]);amp=float(np.ptp(np.array(tail),axis=0).max()) if len(tail)>1 else None
    return dict(old,label=label,resolved=resolved,agree=agree,t_end=at,horizon=T,required_horizon=target,p_end=p,grew100=grew,final_deviation=dev(end),oscillation_amplitude=amp,exploitability_E0=m.E0(p),regularized_gap_Etau=m.Etau(p),solver=method,recovery_error=error,recovery_wall=time.monotonic()-t0,recovery_wall_budget=cap,pilot_integration_speed=speed,pilot_measured=pilot)


def map_cell(task,old,max_seconds=180.):
    P,tau,lam=d.common_task(task);x=np.asarray(task['x']);sys=d.damped.System(P,np.ones(len(x))/len(x),tau,lam,task['algo'])
    need=int(old['budget']); prior_cap=30 if old['tau_index']<=4 else 12
    speed=old.get('steps_run',0)/prior_cap
    cap=min(max_seconds,max(60.,1.5*need/speed if speed>0 else max_seconds));t0=time.monotonic()
    rec=d.damped.iterate(sys,x,[old],min(need,1_000_000_000),time.time()+cap)[0]
    conv=rec['final_dev']<1e-9*max(1,float(max(abs(x))));grew=rec['max_dev']>=100*old['scale']
    full=rec['end'] in ('converged_early','budget')
    resolved=(conv or full or (grew and old['start']=='small' and not old['pred_stable'])) and not old['neutral'] and rec['bt_residual_max']<1e-8
    agree=resolved and (conv if old['pred_stable'] else (grew or not conv))
    return dict(old,**rec,resolved=bool(resolved),agree=bool(agree),label='converged' if conv else ('not_converged' if resolved else 'unresolved'),oscillation_amplitude=rec['tail_amp'],exploitability_E0=sys.E0(rec['p_end']),regularized_gap_Etau=sys.Etau(rec['p_end']),recovery_wall=time.monotonic()-t0,recovery_wall_budget=cap,estimated_iteration_speed=speed,iteration_speed_basis='original steps divided by original shared map cap; conservative lower bound')


def averaged_cell(task,old,max_seconds=180.):
    P,tau,lam=d.common_task(task);x=np.array(task['x']);n=len(x);model=d.core.Model(P,np.ones(n)/n,tau,task['algo']);orig=model.br;t0=time.monotonic()
    def br(mu):
        if time.monotonic()-t0>max_seconds:raise TimeoutError('averaged recovery wall cap')
        return orig(mu)
    model.br=br
    scale=1e-3 if old['start']=='small' else 1.
    start=softmax(x+scale*d.damped.direction(n))[None]
    try:
        rec=d.core.run_flows(model,start,horizons=(60.,300.,1500.),conv_tol=1e-9)
        p=rec['end'][0];dist=float(abs(p-softmax(x)).sum());good=bool(rec['ok'][0] and rec['converged'][0] and dist<1e-7 and model.bt_max_err<1e-8)
        return dict(old,agree=good,resolved=bool(rec['ok'][0]),label='converged' if good else 'unresolved',theory='stable',horizon=rec['T'][0],fixed_point_l1=dist,p_end=p,bt_residual_max=model.bt_max_err,oscillation_amplitude=rec['amp'][0],exploitability_E0=model.E_0(p[None])[0],regularized_gap_Etau=model.E_tau(p[None])[0],recovery_wall=time.monotonic()-t0,recovery_wall_budget=max_seconds)
    except Exception as e:return dict(old,agree=False,resolved=False,label='timeout' if isinstance(e,TimeoutError) else 'solver_fail',recovery_error=str(e),recovery_wall=time.monotonic()-t0,recovery_wall_budget=max_seconds)


def one(arg):
    task,old,cap=arg
    try:return {'flow':flow_cell,'map':map_cell,'averaged':averaged_cell}[task['kind']](task,old,cap)
    except Exception:return dict(old,agree=False,resolved=False,label='recovery_error',recovery_error=traceback.format_exc())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest-store',required=True);ap.add_argument('--group',type=int);ap.add_argument('--batch',type=int);ap.add_argument('--batch-size',type=int,default=32);args=ap.parse_args()
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True);t0=time.monotonic()
    # Original numerical controls gate every recovery job.
    from sim.n16b.check import run
    run()
    manifest=json.loads(read_blob(args.manifest_store,'recovery-manifest.json'))
    if args.batch is not None:
        flat=[(g,i) for g in manifest for i in g['indices']]
        chosen=flat[args.batch*args.batch_size:(args.batch+1)*args.batch_size]
    else:
        chosen=[(manifest[args.group],i) for i in manifest[args.group]['indices']]
    if not chosen:raise RuntimeError('Empty recovery batch')
    sources=json.loads(d.DATA.read_text());cache={};tasks=[];original=[];skipped=[]
    group={'batch':args.batch,'sources':sorted({g['source_run'] for g,i in chosen}),'workers':32,'requested':len(chosen)}
    for g,i in chosen:
        key=(g['source_run'],g['matrix'])
        if key not in cache:
            pref=f"matrix-{g['matrix']}/"
            cache[key]=([json.loads(x) for x in read_blob(g['store'],pref+'cells.jsonl').splitlines()],json.loads(read_blob(g['store'],pref+'fixed-points.json')))
        rr,ff=cache[key];old=rr[i];assert not old.get('resolved'), 'Never rerun resolved cells'
        old=dict(old,source_run=g['source_run'],matrix=g['matrix'],source_cell_index=i)
        choices=[f for f in ff if f['view']=='logit_average' and f['tau_index']==old['tau_index'] and f['lam']==old['lam'] and f['algo']==old['algo'] and f.get('ok')]
        original.append(old)
        if not choices:skipped.append(dict(old,recovery_error='fixed point unavailable'));continue
        task=dict(old,P=sources[g['matrix']]['matrices']['logit_average'],x=choices[0]['x'])
        tasks.append((task,old,g['max_cell_seconds']))
    d.write(out/'original.json',original);d.write(out/'group.json',group);rows=skipped
    d.progress(out,0,n_requested=len(original),n_tasks=len(tasks))
    with (out/'recovered.jsonl').open('w') as f:
        for row in skipped:f.write(json.dumps(d.clean(row))+'\n')
        with concurrent.futures.ProcessPoolExecutor(max_workers=group['workers']) as ex:
            fs=[ex.submit(one,t) for t in tasks]
            for j,fut in enumerate(concurrent.futures.as_completed(fs)):
                row=fut.result();rows.append(row);f.write(json.dumps(d.clean(row))+'\n');f.flush();d.progress(out,(j+1)/len(tasks),cells_done=j+1,cells_total=len(tasks))
    small=[x for x in rows if x.get('start')=='small' and x.get('score_eligible',True)]
    metrics=dict(label_agreement=d.strict_score(rows),**stats(small),requested=len(original),recovered=len(rows))
    d.write(out/'result.json',dict(metrics=metrics,state={'scope':'Only previously unresolved cells; not original full-denominator score','source_runs':group['sources'],'batch':args.batch,'group':args.group,'wall_seconds':time.monotonic()-t0},cost=0.,tracking_url=None))
    d.progress(out,1,**metrics)
if __name__=='__main__':main()
