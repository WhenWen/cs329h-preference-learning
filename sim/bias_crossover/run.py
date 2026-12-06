"""n05d runner. Submit with run.sh; artifacts are durable in the arm's bucket."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from numerics import solve_cell, summarize_curve, frozen_gap
from test_numerics import check_new
sys.path.insert(0,str(Path(__file__).parent/'vendor'))
from test_core import check as legacy_check
from core import cyclic_share


def dump(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


class Store:
    def __init__(self):
        prefix=os.environ.get('LOOP_GCS_DIR','')
        self.bucket=None
        if prefix:
            if not prefix.startswith('gs://'): raise RuntimeError('This arm needs the cpu pool and gs:// credentials')
            from google.cloud import storage
            bucket,_,self.prefix=prefix[5:].partition('/')
            self.bucket=storage.Client().bucket(bucket)
    def put(self,path,key):
        if self.bucket is not None: self.bucket.blob(self.prefix.rstrip('/')+'/'+key).upload_from_filename(str(path))
    def get(self,path,key):
        if self.bucket is None: return False
        blob=self.bucket.blob(self.prefix.rstrip('/')+'/'+key)
        if not blob.exists(): return False
        blob.download_to_filename(str(path)); return True


def curve(task):
    case,tau,ni=task; P=np.array(case['P']); A=(P-P.T)/2; nu=np.array(case['nus'][ni]); nu=nu/nu.sum()
    kappa=cyclic_share(.5+A); rows=[]; previous=None
    baseline,previous=solve_cell(A,tau,0.,nu,previous)
    if not baseline['success']: raise RuntimeError(f"On-policy baseline failed: {case['name']}, {tau}, {ni}")
    for e in np.logspace(-4,0,25):
        try:
            r,proposed=solve_cell(A,tau,float(e),nu,previous)
            if r['success']: previous=proposed
        except Exception as error:
            r=dict(epsilon=float(e),success=False,error=repr(error),traceback=traceback.format_exc())
        r.update(matrix=case['name'],group=case['group'],tau=tau,nu_index=ni+1,nu=nu.tolist(),cyclic_share_kappa=kappa)
        rows.append(r)
    summary=summarize_curve(rows,tau,baseline['spread_X'])
    summary.update(matrix=case['name'],group=case['group'],tau=tau,nu_index=ni+1,source_run=case['source_run'])
    # Frozen-policy MGF is separately labelled: not substituted for the moving fixed point.
    frozen=[dict(epsilon=r['epsilon'],success=True,spread_X=baseline['spread_X'],
                 regularized_gap_Etau=frozen_gap(baseline['p'],baseline['h'],tau,r['epsilon'])) for r in rows]
    frozen_summary=summarize_curve(frozen,tau,baseline['spread_X'])
    return dict(summary=summary,rows=rows,baseline=baseline,frozen_rows=frozen,frozen_summary=frozen_summary,
                matrix=case,normalization='A=(P-P.T)/2; nu normalized to sum 1; uniform rho')


def metrics_of(data,control_error):
    rows=[r for d in data for r in d['rows']]; summaries=[d['summary'] for d in data]
    ratios=[d['crossover_ratio'] for d in summaries if d['crossover_ratio'] is not None]
    n=len(summaries); failed=sum(not r['success'] for r in rows)
    return dict(crossover_ratio_median=float(np.median(ratios)) if ratios else None,
        t2d_upper_violations=sum(r.get('upper_violation',False) for r in rows),
        control_max_error=control_error,label_agreement=None,curves=n,cells=len(rows),solver_failures=failed,
        crossover_identified=len(ratios),crossover_coverage=len(ratios)/n if n else None,
        crossover_factor3_strict_share=sum(r is not None and r<=3 for r in [d['crossover_ratio'] for d in summaries])/n if n else None,
        linear_regime_share=sum(d['linear_regime'] for d in summaries)/n if n else None,
        max_identity_error=max((r.get('identity_error',0.) for r in rows),default=0.),
        max_residual=max((r.get('residual',0.) for r in rows),default=0.))


def plot(data,out,tag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    colors={'F2':'#0072B2','F3':'#D55E00','F4k4':'#009E73'}
    for d in data:
        rows=[r for r in d['rows'] if r['success']]; color=colors[d['summary']['group']]
        axes[0].loglog([r['epsilon'] for r in rows],[max(r['regularized_gap_Etau'],1e-60) for r in rows],color=color,alpha=.35,lw=.8)
        rr=[r for r in rows if r.get('local_slope') is not None]
        axes[1].semilogx([r['epsilon'] for r in rr],[r['local_slope'] for r in rr],color=color,alpha=.35,lw=.8)
        if d['summary']['crossover_epsilon'] is not None:
            axes[2].loglog(d['summary']['predicted_epsilon_at_crossing'],d['summary']['crossover_epsilon'],'o',color=color,alpha=.5,ms=3)
    for value in (1,1.5,2): axes[1].axhline(value,color='gray',ls=':',lw=.7)
    axes[1].set_ylim(-1,5)
    xx=np.logspace(-4,1,100)
    for factor in (1/3,1,3): axes[2].loglog(xx,factor*xx,color='gray',lw=.7,ls=':')
    axes[0].set(xlabel='Off-policy fraction 1 − λ',ylabel='Regularized gap Eτ')
    axes[1].set(xlabel='Off-policy fraction 1 − λ',ylabel='Local log slope')
    axes[2].set(xlabel='Predicted τ / spread(X)',ylabel='Observed slope-1.5 crossover')
    for ax in axes: ax.grid(alpha=.15)
    fig.tight_layout()
    for ext in ('png','pdf'): fig.savefig(out/f'{tag}.{ext}',dpi=170)
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--group',choices=['F2','F3','F4k4','control'],required=True)
    ap.add_argument('--tau',type=float,default=.001); ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--smoke',action='store_true'); ap.add_argument('--skip-first',action='store_true'); args=ap.parse_args()
    start=time.monotonic(); out=Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True,exist_ok=True)
    run=os.environ.get('LOOP_RUN_ID','unknown'); tag=f'n05d_{args.group}_{args.tau:g}_{run}'
    store=Store()
    def progress(f,m):
        with (out/'progress.jsonl').open('a') as fh: fh.write(json.dumps(dict(fraction=f,metrics=m),allow_nan=False)+'\n')
    progress(0.,{'phase':'qualification'})
    control_error=max(legacy_check(),check_new())
    progress(.03,{'control_max_error':control_error})
    cases=json.loads((Path(__file__).parent/'inputs.json').read_text())
    data=[]
    if args.group!='control':
        cases=[c for c in cases if c['group']==args.group]
        if args.smoke: cases=cases[:1]
        if args.skip_first: cases=cases[1:]
        tasks=[(c,args.tau,ni) for c in cases for ni in range(3)]
        pending=[]
        for task in tasks:
            name=f"{task[0]['name']}_t{task[1]:g}_nu{task[2]}.json"; path=out/name
            if store.get(path,'n05d/checkpoints/'+name):
                value=json.loads(path.read_text())
                if all(r['success'] for r in value['rows']): data.append(value); continue
            pending.append((task,name))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(curve,task):name for task,name in pending}
            for future in as_completed(futures):
                value=future.result(); name=futures[future]; data.append(value)
                dump(out/name,value); store.put(out/name,'n05d/checkpoints/'+name)
                progress(.03+.9*len(data)/len(tasks),metrics_of(data,control_error))
        data.sort(key=lambda d:(d['summary']['matrix'],d['summary']['nu_index']))
        plot(data,out,tag)
    metrics=metrics_of(data,control_error)
    rows=[r for d in data for r in d['rows']]
    dump(out/f'{tag}_curves.json',data)
    if rows:
        keys=sorted(set().union(*(r.keys() for r in rows)))
        with (out/f'{tag}_cells.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=keys); writer.writeheader()
            writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)
        ss=[d['summary'] for d in data]
        with (out/f'{tag}_crossovers.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(ss[0])); writer.writeheader(); writer.writerows(ss)
    state={k:max((r[k] for r in rows if r.get(k) is not None),default=None) for k in
           ('exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','cyclic_share_kappa')}
    state.update(oscillation_amplitude=None,scope='Fixed points only; eigenvalues are averaged IPO logit-flow values; no trajectory labels.',
                 elapsed_cpu_host_hours=(time.monotonic()-start)/3600,partial=bool(args.smoke))
    note=f'''# n05d {run}: {args.group}, tau={args.tau}

Measured metrics: {json.dumps(metrics)}

Raw cells: {tag}_cells.csv; curve summaries: {tag}_crossovers.csv; full probabilities, high-precision gap strings, baselines and frozen-policy MGF diagnostic: {tag}_curves.json. Figures: {tag}.png/.pdf.

Prior (planner): 70% that the median observed crossover is within factor three; 95% of no upper-bound violations. These are priors, not updated findings. A read must qualify the separate control and inspect solver coverage before updating confidence. No repeats: these population roots are deterministic.

Derived hypothesis tested: a large scaled spread may cause an approximately linear gap. Both policy and X change along the actual curve; a tiny weight on the maximum X can delay exponential dominance. The frozen-policy diagnostic is not experimental evidence of a crossover in the moving-policy gap.

Censoring: identifiable-only ratio median is reported beside coverage and strict factor-three share. Curves without a crossing are not assigned a fabricated finite ratio. Gaps <=1e-40 are not used in slopes. Solver failures remain rows and reduce coverage. label_agreement and oscillation_amplitude are null because no trajectories were run. A slope-1.5 crossover is not automatically a sustained linear regime.

Reader: copy artifacts under shared/results/block5/crossover/ with run ID retained, figures under shared/figures/, and update the block-5 section. If a verified upper violation exists, report its exact row in the main checkout's theory/scratch/NUMERIC-CONFLICT-T2d.md. Do not call a failed crossover prediction a theorem conflict.
'''
    (out/f'{tag}.md').write_text(note)
    for path in out.glob(tag+'*'):
        folder='keep/n05d/figures/' if path.suffix in ('.png','.pdf') else 'n05d/'
        store.put(path,folder+path.name)
    result=dict(metrics=metrics,state=state,cost=0.,tracking_url='',artifacts=dict(
        bucket_prefix=os.environ.get('LOOP_GCS_DIR','')+'/n05d/',
        figure_bucket_prefix=os.environ.get('LOOP_GCS_DIR','')+'/keep/n05d/figures/',
        reader_destination='shared/results/block5/crossover/',figure_destination='shared/figures/'))
    dump(out/'result.json',result); progress(1.,metrics); print(json.dumps(result),flush=True)
    if metrics['solver_failures']: raise SystemExit('Unresolved numerical cells; artifacts retained for repair')


if __name__=='__main__': main()
