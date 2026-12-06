"""Pool saved n05d curves and independently audit their numerical observables on CPU."""
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from scipy.special import softmax, logsumexp
from google.cloud import storage
from numerics import frozen_gap, summarize_curve


def main():
    begin=time.monotonic(); out=Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True,exist_ok=True)
    run=os.environ['LOOP_RUN_ID']; client=storage.Client(); bucket=client.bucket('marin-us-central1')
    prefix='kaiyuew/research-loop/rloop-73aae347-'
    data=[]; receipts=[]
    ids=['r0780','r0781']+[f'r{x:04}' for x in range(887,899)]
    def progress(frac,metrics):
        with (out/'progress.jsonl').open('a') as f: f.write(json.dumps(dict(fraction=frac,metrics=metrics))+'\n')
    progress(0.,{'phase':'read_sources'})
    for i,source in enumerate(ids):
        blobs=[b for b in client.list_blobs(bucket,prefix=prefix+source+'/n05d/') if b.name.endswith('_curves.json')]
        assert len(blobs)==1,(source,len(blobs))
        content=blobs[0].download_as_bytes(); curves=json.loads(content)
        receipts.append(dict(run=source,uri='gs://marin-us-central1/'+blobs[0].name,sha256=hashlib.sha256(content).hexdigest(),curves=len(curves)))
        for d in curves: d['measurement_run']=source
        data.extend(curves); progress(.6*(i+1)/len(ids),{'curves_loaded':len(data)})
    assert len(data)==396,len(data)
    keys=[(d['summary']['matrix'],d['summary']['tau'],d['summary']['nu_index']) for d in data]
    assert len(set(keys))==396,'duplicate curves'
    manifest=json.loads((Path(__file__).parent/'inputs.json').read_text())
    expected={(m['name'],t,ni) for m in manifest for t in (.001,.003,.01,.03) for ni in (1,2,3)}
    assert set(keys)==expected,'missing or foreign configurations'
    eps=np.logspace(-4,0,25); rows=[]; audits=[]
    for d in data:
        P=np.array(d['matrix']['P']); A=(P-P.T)/2; t=d['summary']['tau']; nu=np.array(d['matrix']['nus'][d['summary']['nu_index']-1]); nu/=nu.sum()
        assert len(d['rows'])==25 and all(r['success'] for r in d['rows'])
        assert np.allclose([r['epsilon'] for r in d['rows']],eps,rtol=1e-14,atol=0)
        for r in d['rows']:
            p=np.array(r['p']); lp=np.array(r['log_p']); e=r['epsilon']; v=A@(e*nu+(1-e)*p)
            residual=max(abs(t*(lp-lp[-1])-(v-v[-1])))
            gap=t*(logsumexp(A@p/t)+np.dot(p,lp))
            upper=e*(p@A@nu+max(abs(A@(p-nu))))
            audits.append((residual,abs(gap-r['regularized_gap_Etau']),abs(upper-r['upper_bound']),max(abs(softmax(lp)-p))))
            rows.append({**r,'measurement_run':d['measurement_run']})
    audit=np.array(audits)
    assert audit.max()<1e-12,audit.max(axis=0)
    def summarize(ds):
        ss=[d['summary'] for d in ds]; rr=[r for d in ds for r in d['rows']]
        ratios=[s['crossover_ratio'] for s in ss if s['crossover_ratio'] is not None]
        near=[s['near_slope'] for s in ss if s['near_slope'] is not None]
        frozen=[d['frozen_summary']['crossover_ratio'] for d in ds if d['frozen_summary']['crossover_ratio'] is not None]
        signed=[s['crossover_epsilon']/s['predicted_epsilon_at_crossing'] for s in ss if s['crossover_ratio'] is not None]
        return dict(curves=len(ds),cells=len(rr),crossover_identified=len(ratios),
          right_censored=sum(s['status']=='right_censored' for s in ss),unresolved_or_zero=sum(s['status']=='unresolved_or_zero' for s in ss),
          crossover_ratio_median=float(np.median(ratios)) if ratios else None,
          observed_over_predicted_median=float(np.median(signed)) if signed else None,
          factor3_count=sum(r<=3 for r in ratios),linear_regime_count=sum(s['linear_regime'] for s in ss),
          near_slope_median=float(np.median(near)) if near else None,near_slope_range=[float(min(near)),float(max(near))] if near else None,
          frozen_crossover_identified=len(frozen),frozen_crossover_ratio_median=float(np.median(frozen)) if frozen else None,
          t2d_upper_violations=sum(r['upper_violation'] for r in rr),solver_failures=sum(not r['success'] for r in rr),
          max_residual=max(r['residual'] for r in rr),max_identity_error=max(r['identity_error'] for r in rr),
          min_bound_slack=min(r['bound_slack'] for r in rr))
    pooled=summarize(data)
    groups=[]
    for group in ('F2','F3','F4k4'):
        for tau in (.001,.003,.01,.03):
            ds=[d for d in data if d['summary']['group']==group and d['summary']['tau']==tau]
            groups.append(dict(group=group,tau=tau,**summarize(ds)))
    # Independent calibration of the operational slope-1.5 crossover, not a changed scoring rule.
    reference=[dict(epsilon=float(e),success=True,regularized_gap_Etau=frozen_gap([.5,.5],[-1.,1.],.01,e),spread_X=2.) for e in eps]
    reference=summarize_curve(reference,.01,2.)
    payload=dict(pooled=pooled,by_family_tau=groups,source_receipts=receipts,
                 independent_audit_max=dict(zip(('root_residual','gap_discrepancy','upper_discrepancy','log_probability_discrepancy'),audit.max(axis=0).tolist())),
                 symmetric_logcosh_calibration=reference)
    tag=f'n05d_review_{run}'
    (out/f'{tag}.json').write_text(json.dumps(payload,indent=2)+'\n')
    for name,table in (('table',groups),('crossovers',[dict(measurement_run=d['measurement_run'],**d['summary']) for d in data])):
        with (out/f'{tag}_{name}.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    (out/f'{tag}_curves.json').write_text(json.dumps(data)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    colors=['#0072B2','#D55E00','#009E73','#CC79A7']
    for col,group in enumerate(('F2','F3','F4k4')):
        for tau,color in zip((.001,.003,.01,.03),colors):
            ds=[d for d in data if d['summary']['group']==group and d['summary']['tau']==tau]
            yy=np.array([[r['local_slope'] if r['local_slope'] is not None else np.nan for r in d['rows']] for d in ds])[:,1:-1]
            median=np.nanmedian(yy,axis=0); lo,hi=np.nanpercentile(yy,[10,90],axis=0)
            axes[0,col].semilogx(eps[1:-1],median,label=f'τ={tau:g}',color=color)
            axes[0,col].fill_between(eps[1:-1],lo,hi,color=color,alpha=.10)
            for d in ds:
                s=d['summary']
                if s['crossover_epsilon'] is not None: axes[1,col].loglog(s['predicted_epsilon_at_crossing'],s['crossover_epsilon'],'o',ms=3,color=color,alpha=.6)
        axes[0,col].set_title(group.replace('F4k4','F4, κ=1')); axes[0,col].set_xlabel('Off-policy fraction 1 − λ')
        axes[0,col].set_ylabel('Local slope (median; 10–90% band)')
        for v in (1,1.5,2): axes[0,col].axhline(v,color='gray',ls=':',lw=.6)
        xx=np.logspace(-4,1,100)
        for scale in (1/3,1,3): axes[1,col].loglog(xx,scale*xx,color='gray',ls=':',lw=.6)
        axes[1,col].set(xlabel='Predicted τ / spread(X)',ylabel='Measured slope-1.5 crossover',xlim=(1e-4,10),ylim=(1e-4,1))
    axes[0,0].legend(fontsize=8); fig.tight_layout()
    for ext in ('png','pdf'): fig.savefig(out/f'{tag}.{ext}',dpi=180)
    plt.close(fig)
    progress(.9,pooled)
    target=os.environ['LOOP_GCS_DIR']; bname,_,stem=target[5:].partition('/'); destination=client.bucket(bname)
    for path in out.glob(tag+'*'):
        folder='keep/n05d_review/' if path.suffix in ('.png','.pdf') else 'n05d_review/'
        destination.blob(stem+'/'+folder+path.name).upload_from_filename(str(path))
    metrics={**pooled,'label_agreement':None,'independent_audit_max_error':float(audit.max())}
    state={k:max(r[k] for r in rows) for k in ('exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','cyclic_share_kappa')}
    state.update(oscillation_amplitude=None,scope='Read of existing fixed-point curves; no new dynamics.',elapsed_cpu_host_hours=(time.monotonic()-begin)/3600)
    result=dict(metrics=metrics,state=state,cost=0.,tracking_url='',artifacts=dict(prefix=target+'/n05d_review/',figures=target+'/keep/n05d_review/'))
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n'); progress(1.,metrics); print(json.dumps(payload),flush=True)


if __name__=='__main__': main()
