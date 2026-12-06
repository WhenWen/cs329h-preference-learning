"""Block 5 sharded experiment; invoke via run.sh on Iris CPU hosts."""
import argparse
import csv
import json
import os
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.special import softmax
from core import basis, bt_fit, solve, gap, diagnostics, cyclic_share
from families import families
from test_core import check

TAUS=(.05,.1,.3)


def slope(xs,ys,mask):
    x=np.asarray(xs); y=np.asarray(ys); m=np.asarray(mask)&(y>1e-12)&np.isfinite(y)
    if m.sum()<3: return None
    return float(np.polyfit(np.log(x[m]),np.log(y[m]),1)[0])


def compute(case):
    P=case['P']; n=len(P); Q=basis(n); rng=np.random.default_rng(0)
    u=np.ones(n)/n; A=P-.5; name=case['name']; rows=[]
    def row(kind,**kw):
        rows.append({'matrix':name,'group':case['group'],'kind':kind,'n':n,'cyclic_share_kappa':cyclic_share(P),**kw})
    r,res=bt_fit(P,u); w=P@u
    ii,jj=np.triu_indices(n,1); dw=w[ii]-w[jj]; dr=r[ii]-r[jj]
    comparable=abs(dw)>1e-10
    agreement=float(np.mean(np.sign(dw[comparable])==np.sign(dr[comparable]))) if comparable.any() else 1.
    ties=float(max(abs(dr[~comparable]),default=0.))
    row('borda',borda_rank_agreement=agreement,tie_reward_error=ties,residual=res,reward=r.tolist())
    if case['bt']:
        for j in range(4):
            rr,rrerr=bt_fit(P,rng.dirichlet(np.ones(n)))
            row('bt_invariance',start=j,distance=float(max(abs(rr-r))),residual=rrerr)
    # Random matrices supplement T1 and T2c only, as specified by node n05.
    if case['group']!='random':
        for alg in ('ipo','dpo'):
            temperatures=TAUS if alg=='ipo' else sorted(set(TAUS)|{round(float(t),12) for t in np.logspace(-3,0,13)},reverse=True)
            for tau in temperatures:
                canonical=None; cluster=[]
                for j in range(50):
                    start=np.zeros(n-1) if j==0 else rng.normal(size=n-1)*(1 if j<25 else 4)
                    z,res,ok=solve(P,float(tau),alg,start=start)
                    p=softmax(Q@z)
                    if ok:
                        if canonical is None: canonical=p
                        if all(np.linalg.norm(p-v,1)>1e-6 for v in cluster): cluster.append(p)
                        dg=diagnostics(P,p,tau,alg) if min(p)>1e-250 else dict(exploitability_E0=float(max(A@p)),regularized_gap_Etau=gap(P,p,tau),max_real_eigenvalue=None,cyclic_share_kappa=cyclic_share(P),eigenvalue_unresolved_boundary=True)
                    else: dg={}
                    row('fixed',algorithm=alg,tau=float(tau),start=j,success=ok,residual=res,
                        distance=float(np.linalg.norm(p-canonical,1)) if canonical is not None else None,
                        cluster_count=len(cluster),p=p.tolist(),logits=(Q@z).tolist(),initial_logits=(Q@start).tolist(),**dg)
        for tau in TAUS:
            z,res,ok=solve(P,tau,'ipo'); assert ok,(name,'ipo target',res)
            target=softmax(Q@z)
            nus=[u]+[rng.dirichlet(np.ones(n)) for _ in range(3)]
            for ni,nu in enumerate(nus):
                es=[]; ds=[]; eps=np.logspace(-4,0,17); last=z
                for e in eps:
                    zz,rr,good=solve(P,tau,'ipo',1-e,nu,start=last)
                    p=softmax(Q@zz); dg=diagnostics(P,p,tau,'ipo',1-e,nu)
                    ee=dg['regularized_gap_Etau']; dist=float(np.linalg.norm(p-target,1))
                    upper=float(e*(p@A@nu+max(abs(A@(p-nu)))))
                    row('bias',algorithm='ipo',tau=tau,nu_index=ni,nu=nu.tolist(),epsilon=float(e),lam=float(1-e),
                        success=good,residual=rr,distance=dist,upper_bound=upper,bound_slack=upper-ee,p=p.tolist(),**dg)
                    es.append(ee if good else np.nan); ds.append(dist if good else np.nan); last=zz
                row('bias_slope',tau=tau,nu_index=ni,
                    bias_slope_near_onpolicy=slope(eps,es,eps<=.01000001),
                    bias_slope_far=slope(eps,es,eps>=.25),distance_slope_near=slope(eps,ds,eps<=.01000001),
                    gap_floor=1e-12,degenerate=bool(np.nanmax(es)<1e-12))
    if case['cubic']:
        B=A/(2*max(abs(A).flat)); cs=np.logspace(-2.5,np.log10(.45),15)
        for tau in TAUS:
            distances=[]
            for c in cs:
                Pc=.5+c*B
                zd,rd,od=solve(Pc,tau,'dpo'); zi,ri,oi=solve(Pc,tau/4,'ipo')
                pd=softmax(Q@zd); pi=softmax(Q@zi); distance=float(np.linalg.norm(pd-pi,1))
                row('cubic',tau=tau,c=float(c),distance=distance,success=od and oi,residual=max(rd,ri),
                    p=pd.tolist(),ipo_p=pi.tolist(),exploitability_E0=float(max((Pc-.5)@pd)),regularized_gap_Etau=gap(Pc,pd,tau/4))
                distances.append(distance if od and oi else np.nan)
            row('cubic_slope',tau=tau,c3_slope=slope(cs,distances,cs<=.1),
                c3_slope_floor2=slope(cs,distances,(cs<=.1)&(np.asarray(distances)>2e-12)),
                degenerate=bool(np.nanmax(distances)<1e-12),gap_floor=1e-12)
    return {'case':{**case,'P':P.tolist()},'rows':rows}


def clean(v):
    if isinstance(v,dict): return {k:clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [clean(x) for x in v]
    if isinstance(v,(np.bool_,)): return bool(v)
    if isinstance(v,(np.integer,)): return int(v)
    if isinstance(v,(float,np.floating)): return float(v) if np.isfinite(v) else None
    return v


def write_json(path,data):
    path.write_text(json.dumps(clean(data),allow_nan=False,indent=2))


class Store:
    def __init__(self):
        prefix=os.environ.get('LOOP_GCS_DIR','')
        self.bucket=None
        if prefix.startswith('gs://'):
            from google.cloud import storage
            bucket,_,self.prefix=prefix[5:].partition('/')
            self.bucket=storage.Client().bucket(bucket)
        elif prefix:
            raise RuntimeError(f'CPU arm requires gs:// store, received {prefix}')
    def put(self,path,key):
        if self.bucket is not None:
            self.bucket.blob(self.prefix.rstrip('/')+'/'+key).upload_from_filename(str(path))
    def get(self,key,path):
        if self.bucket is None: return False
        blob=self.bucket.blob(self.prefix.rstrip('/')+'/'+key)
        if not blob.exists(): return False
        blob.download_to_filename(str(path)); return True


def summarize(rows):
    def vals(key): return [r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])]
    def median(key): return float(np.median(vals(key))) if vals(key) else None
    fixed=[r for r in rows if r['kind']=='fixed']
    failed=sum(not r['success'] for r in rows if 'success' in r)
    return {'borda_rank_agreement':min(vals('borda_rank_agreement'),default=None),
            'c3_slope':median('c3_slope'),'bias_slope_near_onpolicy':median('bias_slope_near_onpolicy'),
            'bias_slope_far':median('bias_slope_far'),'label_agreement':None,
            'solver_failures':failed,'fixed_starts':len(fixed),'rows':len(rows),
            'ipo_max_clusters':max((r['cluster_count'] for r in fixed if r['algorithm']=='ipo'),default=None),
            'dpo_max_clusters':max((r['cluster_count'] for r in fixed if r['algorithm']=='dpo'),default=None),
            'cubic_identifiable_curves':len(vals('c3_slope')),
            'bias_identifiable_curves':len(vals('bias_slope_near_onpolicy'))}


def figures(rows,directory,tag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,3,figsize=(12,3.4))
    for kind,xx,yy,ax in [('cubic','c','distance',axs[0]),('bias','epsilon','regularized_gap_Etau',axs[1]),('fixed','tau','exploitability_E0',axs[2])]:
        curves={}
        for r in rows:
            if r['kind']!=kind or not r.get('success',True): continue
            if kind=='fixed' and (r['start']!=0 or r['algorithm']!='dpo'): continue
            key=(r['matrix'],r.get('tau') if kind!='fixed' else None,r.get('nu_index'))
            if r.get(yy,0)>1e-15: curves.setdefault(key,[]).append((r[xx],r[yy]))
        for curve in curves.values():
            curve.sort(); x,y=zip(*curve); ax.loglog(x,y,alpha=.35,lw=.8,color='#0072B2')
        ax.set_xlabel({'c':'Preference strength c','epsilon':'Off-policy share 1 − λ','tau':'DPO temperature τ'}[xx])
        ax.set_ylabel({'distance':'DPO–IPO ℓ1 distance','regularized_gap_Etau':'Regularized gap Eτ','exploitability_E0':'Exploitability E0'}[yy])
        ax.grid(alpha=.15)
    fig.tight_layout()
    for ext in ('png','pdf'): fig.savefig(directory/f'{tag}.{ext}',dpi=160)
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--group',required=True); ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--smoke',action='store_true'); args=ap.parse_args()
    begin=time.monotonic(); out=Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True,exist_ok=True)
    run=os.environ.get('LOOP_RUN_ID','unknown'); tag=f'block5_{args.group}_{run}'
    store=Store(); control_error=check()
    with (out/'progress.jsonl').open('a') as f: f.write(json.dumps({'fraction':.01,'metrics':{'control_max_error':control_error}})+'\n')
    if args.group=='control':
        case={'name':'control_asymmetric','P':np.array([[.5,.58,.27],[.42,.5,.64],[.73,.36,.5]]),
              'group':'control','cubic':True,'bt':False} # Synthetic control, outside the preregistered cells.
        data=compute(case); rows=data['rows']; P=case['P']; es=np.logspace(-4,-2,9)
        ys=[]
        for e in es:
            z,res,ok=solve(P,.1,'ipo',1-e); assert ok
            ys.append(gap(P,softmax(basis(3)@z),.1))
        rows.append({'kind':'bias_slope','bias_slope_near_onpolicy':slope(es,ys,np.ones(len(es),dtype=bool))})
        write_json(out/f'{tag}_matrices.json',[data['case']])
        m=summarize(rows)
        assert m['solver_failures']==0, m
        assert 2.7<m['c3_slope']<3.3, m
        assert 1.9<m['bias_slope_near_onpolicy']<2.1, m
    else:
        cases=[c for c in families() if c['group']==args.group]
        if not cases: raise ValueError(args.group)
        if args.smoke:
            # Full requested cells on one matrix, reusable as a completion checkpoint.
            cases=cases[:1]
        rows=[]; matrices=[]; pending=[]
        for case in cases:
            path=out/f"{case['name']}.json"
            if store.get('block5/checkpoints/'+path.name,path):
                data=json.loads(path.read_text()); rows.extend(data['rows']); matrices.append(data['case'])
            else: pending.append(case)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(compute,c):c for c in pending}
            for future in as_completed(futures):
                data=future.result(); rows.extend(data['rows']); matrices.append(data['case'])
                path=out/f"{data['case']['name']}.json"; write_json(path,data); store.put(path,'block5/checkpoints/'+path.name)
                with (out/'progress.jsonl').open('a') as f:
                    f.write(json.dumps({'fraction':len(matrices)/len(cases),'metrics':summarize(rows)})+'\n')
        write_json(out/f'{tag}_matrices.json',matrices)
    write_json(out/f'{tag}_rows.json',rows)
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with (out/f'{tag}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=keys); writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,list) else v for k,v in clean(r).items()} for r in rows)
    figures(rows,out,tag)
    metrics=summarize(rows); metrics['control_max_error']=control_error
    state={key:max((r[key] for r in rows if r.get(key) is not None),default=None) for key in
           ('exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','cyclic_share_kappa')}
    state.update(oscillation_amplitude=None,scope='Fixed-point root census; no trajectories. Eigenvalues refer to the averaged exact-map logit flow, not two-timescale dynamics.',
                 elapsed_cpu_host_hours=(time.monotonic()-begin)/3600,partial=bool(args.smoke))
    notes=f'''# Block 5 shard {args.group}: {run}\n\nMeasured metrics: {json.dumps(metrics,indent=2)}\n\nRaw rows: {tag}.csv and {tag}_rows.json. Matrices: {tag}_matrices.json. Figure: {tag}.png and .pdf.\n\nThis is a fixed-point census. label_agreement and oscillation_amplitude are unavailable because there are no trajectories. A solver failure is not evidence of nonexistence or divergence. All start residuals are retained. Cluster counts use ℓ1 threshold 1e-6 and do not prove uniqueness. Zero-gap curves have null slopes. C3 normalization and generator choices are documented in prereg-amendments.md.\n\nPrior: about 95% that uniform BT preserves Borda order; 85% that identifiable cubic slopes exceed 2.7 and near-policy bias slopes exceed 1.7. The read agent must update confidence from these tables after qualifying the separate control, checking failures and noise floors.\n\nIf near-policy slopes are quadratic, publish the affected rows to shared/results/block5 before updating theory/scratch/NUMERIC-CONFLICT-T2d.md in the main checkout; report far-policy slopes separately, without assuming linearity there.\n'''
    (out/f'{tag}.md').write_text(notes)
    for path in out.glob(tag+'*'):
        prefix='keep/block5/figures/' if path.suffix in ('.png','.pdf') else 'block5/'
        store.put(path,prefix+path.name)
    write_json(out/'result.json',{'metrics':metrics,'state':state,'cost':0.,'tracking_url':'',
                               'artifacts':{'bucket_prefix':os.environ.get('LOOP_GCS_DIR','')+'/block5/',
                                            'reader_destination':'shared/results/block5/','figure_destination':'shared/figures/','figure_bucket_prefix':os.environ.get('LOOP_GCS_DIR','')+'/keep/block5/figures/'}})
    with (out/'progress.jsonl').open('a') as f:
        f.write(json.dumps({'fraction':1.,'metrics':clean(metrics)})+'\n')
    print(json.dumps(clean(metrics)),flush=True)


if __name__=='__main__': main()
