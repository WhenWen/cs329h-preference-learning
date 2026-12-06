"""Read raw cells, audit removed shifts, and report p*-weighted cyclic shares."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from core import basis, jacobian
from delta import source_data, weighted_hodge, Writer

def read_source(spec):
    mats,df=source_data(spec['run'],spec['status']=='done')
    if not len(df):return spec,mats,df,[]
    df['source_run']=spec['run']
    info=[]
    V=basis(10)
    for mat in mats['matrices']:
        for root in mat['roots']:
            p=np.asarray(root['p']);r=np.asarray(root['r']);P=np.asarray(mat['P'])
            tau=mats['configuration']['tau'];lam=root['lambda']
            z=np.r_[V.T@r,V.T@(r/tau)]
            mask=(df.draw==mat['draw'])&(df.lam==lam)
            df.loc[mask,'cyclic_share_kappa_w']=weighted_hodge(mat['Y'],p)
            for alpha in df.loc[mask,'alpha'].unique():
                J=jacobian(z,P,tau,lam,alpha,V)
                norm=float(np.linalg.norm(J,2))
                df.loc[mask&(df.alpha==alpha),'c5_neutral']=abs(float(df.loc[mask&(df.alpha==alpha),'max_real_eigenvalue'].iloc[0]))<=1e-8*norm
            info.append({'source_run':spec['run'],'kind':mats['configuration']['kind'],
                         'strength':mats['configuration']['strength'],'tau':tau,'draw':mat['draw'],'lam':lam,
                         'cyclic_share_kappa_w':weighted_hodge(mat['Y'],p),
                         'cyclic_share_kappa':float(df.loc[mask,'cyclic_share_kappa'].iloc[0]) if mask.any() else None,
                         'min_p':float(p.min())})
    return spec,mats,df,info

def bt_audit(sources):
    import mpmath as mp
    mp.mp.dps=80
    records=[]
    for spec,mats,df,info in sources:
        if mats['configuration']['kind']!='BT':continue
        tau=mp.mpf(str(mats['configuration']['tau']))
        for mat in mats['matrices']:
            for root in mat['roots']:
                r=[mp.mpf(str(v)) for v in root['r']];n=len(r)
                ex=[mp.exp(v/tau) for v in r];p=[v/sum(ex) for v in ex]
                lam=mp.mpf(str(root['lambda']));mu=[(1-lam)/n+lam*v for v in p]
                # Orthonormal centered Helmert basis, built in 80 digits.
                V=mp.matrix(n,n-1)
                for k in range(n-1):
                    for i in range(k+1):V[i,k]=1/mp.sqrt((k+1)*(k+2))
                    V[k+1,k]=-(k+1)/mp.sqrt((k+1)*(k+2))
                H=mp.matrix(n)
                for i in range(n):
                    for j in range(i):
                        sig=1/(1+mp.exp(-(r[i]-r[j])))
                        wij=mu[i]*mu[j]*sig*(1-sig)
                        H[i,j]=H[j,i]=-wij;H[i,i]+=wij;H[j,j]+=wij
                ev=mp.eigsy(V.T*H*V,eigvals_only=True)
                hmin=ev[0]
                assert hmin>0
                records.append({'source_run':spec['run'],'tau':float(tau),'lambda':root['lambda'],
                                'hessian_min_80_digits':mp.nstr(hmin,60),
                                'leading_rate_alpha_0_01':mp.nstr(max(-1,-mp.mpf('.01')*hmin),60),
                                'interpretation':'derived BT K=0: spectrum consists of -alpha*eig(H_centered) and nine -1 modes; rare sampling masses yield physical tiny decay rates'})
    return records

def main():
    w=Writer();w.progress(0,{})
    specs=json.loads(Path('sim/block3/delta_sources.json').read_text())
    data=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,item in enumerate(pool.map(read_source,specs)):
            data.append(item)
            spec,mats,df,info=item
            w.save(f'audit_source_cells_{spec["run"]}_{w.run}.csv',df)
            w.save(f'audit_source_matrices_{spec["run"]}_{w.run}.json',mats)
            if (i+1)%16==0:w.progress((i+1)/len(specs)*.8,{'sources_read':i+1})
    df=pd.concat([a[2] for a in data],ignore_index=True)
    assert len(df)>0
    cols=['source_run','draw','lam','alpha','start_size']
    assert not df.duplicated(cols).any()
    weights=pd.DataFrame([r for a in data for r in a[3]])
    w.save(f'weighted_hodge_{w.run}.csv',weights)
    spectral=df[df.start_size==.001].copy()
    small=spectral.copy();large=df[df.start_size==1].copy()
    # Old score is kept verbatim. New strict score keeps neutral/unresolved cells
    # in denominator and splits local and large starts (C5), never averages arms.
    def score(g):
        neutral=g.c5_neutral.astype(bool)
        match=((~g.unstable)&(g.label=='converged')) | (g.unstable&g.label.isin(['limit cycle','diverged']))
        eligible=~neutral & ~g.slow & (g.label!='unresolved')
        return {'strict':float((match&eligible).mean()),
                'resolved_only':float(match[eligible].mean()) if eligible.any() else None,
                'denominator':len(g),'resolved_denominator':int(eligible.sum()),
                'neutral_count':int(neutral.sum()),'unresolved_count':int((g.label=='unresolved').sum())}
    bt=(spectral.kind=='BT')|((spectral.kind=='F4')&(spectral.kappa_target==0))
    probit=spectral.kind=='probit'
    btcount=int(spectral.loc[bt,'unstable'].sum());pcount=int(spectral.loc[probit,'unstable'].sum())
    smallscore=score(small);largescore=score(large)
    original=float(df.agreement_lower.mean())
    wa=[]
    for (k,s,t),g in spectral[spectral.kind=='F4'].groupby(['kappa_target','strength','tau']):
        drawn=[]
        for draw,dg in g.groupby('draw'):
            widths=[]
            for lam,lg in dg.groupby('lam'):
                lg=lg.sort_values('alpha');ids=np.flatnonzero(lg.unstable.to_numpy());loga=np.log10(lg.alpha.to_numpy())
                segs=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1) if len(ids) else []
                widths.append(sum(loga[seg[-1]]-loga[seg[0]] for seg in segs))
            drawn.append({'draw':int(draw),'has_window':bool(dg.unstable.any()),'max_width_log10_lower':float(max(widths)),
                          'cell_count':len(dg),'complete':len(dg)==125})
        wa.append({'kappa':k,'strength':s,'tau':t,'matrix_count':len(drawn),
                   'window_share_by_kappa':float(np.mean([r['has_window'] for r in drawn])),
                   'draws':drawn})
    w.save(f'window_summary_{w.run}.json',wa)
    V=basis(10)
    check={'basis_shape':list(V.shape),'jacobian_shape':[18,18],
           'shift_projection_error':float(np.max(abs(V.T@np.ones(10)))),
           'orthogonality_error':float(np.max(abs(V.T@V-np.eye(9)))),
           'bt_80_digit_physical_rates':bt_audit(data)}
    w.save(f'eigenvalue_audit_{w.run}.json',check)
    pending=[s['run'] for s in specs if s['status']!='done']
    scoring={'evidence_run':w.run,'status':'partial pending original stragglers and C4 extensions',
             'sources':[s['run'] for s in specs], 'outstanding_original':pending,
             'original_both_starts_strict':original,'small_start_c5':smallscore,'large_start_c5':largescore,
             'old_to_new':{'old':'median of unequal shard means (invalid scoring unit)','new':'one vote per raw cell, separate starts; neutral/unresolved retained'},
             'p03a':{'value':btcount,'unit':'unique BT spectral cells including F4 kappa=0','denominator':int(bt.sum()),'holds_observed':btcount==0},
             'p03b':{'value':pcount,'unit':'unique probit spectral cells','denominator':int(probit.sum()),'holds_observed':pcount==0},
             'p03c':{'value':smallscore['strict'],'unit':'small-start dynamical cells','denominator':len(small),'final_verdict':'pending C4 extensions'},
             'caveat':'C5 conservative norm threshold applied; high precision physical-rate check is BT only. Near-zero non-BT rates remain neutral, not declared stable.'}
    w.save(f'scoring_{w.run}.json',scoring)
    # Ready-to-copy report section, not an overwrite of the assembled report.
    text=f'''### Block 3: partial raw-cell audit ({w.run})

Measured {len(specs)-len(pending)}/{len(specs)} original shards finished; outstanding: {', '.join(pending)}.
Raw-cell counts: BT unstable {btcount}/{int(bt.sum())}; probit unstable {pcount}/{int(probit.sum())}.
Original both-start lower agreement: {original:.6f}. C5 small-start strict: {smallscore['strict']:.6f}; resolved-only: {smallscore['resolved_only']}.
Large-start strict: {largescore['strict']:.6f}. These are interim; selected slow/unresolved starts have C4 extensions pending.
Shift directions were excluded by the 10x9 basis; high-precision BT Hessian rates are in eigenvalue_audit_{w.run}.json.
Weighted cyclic shares: weighted_hodge_{w.run}.csv. Scoring units and denominators: scoring_{w.run}.json.
Every original cell stays in its denominator. No final p03c verdict is claimed before the extensions are merged.
'''
    report=w.raw/f'section_{w.run}.md';report.write_text(text);w.upload(report)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(5.5,3.5))
    for s in [.5,1,2]:
        rows=[a for a in wa if a['tau']==.05 and a['strength']==s]
        ax.plot([r['kappa'] for r in rows],[r['window_share_by_kappa'] for r in rows],marker='o',label=f'strength {s:g}')
    ax.set(xlabel='Cyclic share kappa',ylabel='Share of observed matrices with a window',ylim=(-.03,1.03));ax.legend();fig.tight_layout()
    fd=w.out/'shared/figures';fd.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf']:
        dest=fd/f'block3_raw_audit_{w.run}.{ext}';fig.savefig(dest,dpi=180);w.upload(dest)
        if w.bucket is not None:w.bucket.blob(w.prefix+'/keep/figures/'+dest.name).upload_from_filename(str(dest))
    metrics={'bt_window_cells':btcount,'probit_window_cells':pcount,'label_agreement':smallscore['strict'],
             'label_agreement_large':largescore['strict'],'original_label_agreement':original,'trajectory_count':len(df),
             'shift_projection_error':check['shift_projection_error']}
    state={k:float(df[k].max()) for k in ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa']}
    state.update(scoring=scoring,scope='read only; no production trajectories rerun')
    w.finish(metrics,state)

if __name__=='__main__':main()
