"""Final raw-cell merge; no trajectory is rerun."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import io,json,os
import numpy as np
import pandas as pd
from google.cloud import storage as gcs
from delta import Writer,source_data,weighted_hodge,SOURCE_PREFIX
from core import basis,jacobian

KEY=['source_run','draw','lam','alpha_key','start_size']

def original(run):
    mats,df=source_data(run,True)
    df['source_run']=run;df['alpha_key']=df.alpha.round(10)
    rates={};weights={};V=basis(10);tau=mats['configuration']['tau']
    for mat in mats['matrices']:
        P=np.array(mat['P'])
        for root in mat['roots']:
            r=np.array(root['r']);lam=root['lambda'];draw=mat['draw']
            z=np.r_[V.T@r,V.T@(r/tau)]
            weights[draw,lam]=weighted_hodge(mat['Y'],root['p'])
            for a in df.alpha.unique():
                rates[draw,lam,round(a,10)]=1e-8*np.linalg.norm(jacobian(z,P,tau,lam,a,V),2)
    df['c5_neutral']=[abs(row.max_real_eigenvalue)<=rates[row.draw,row.lam,row.alpha_key] for row in df.itertuples()]
    df['cyclic_share_kappa_w']=[weights[row.draw,row.lam] for row in df.itertuples()]
    df['agreement_c5']=((~df.c5_neutral)&(~df.slow)&(((~df.unstable)&(df.label=='converged'))|(df.unstable&df.label.isin(['limit cycle','diverged'])))).astype(int)
    return df

def extension(run):
    b=gcs.Client().bucket('marin-us-central1')
    path=SOURCE_PREFIX+run+'/shared/results/block3/'+f'extension_cells_{run}.csv'
    df=pd.read_csv(io.StringIO(b.blob(path).download_as_text()))
    df['alpha_key']=df.alpha.round(10);df['extension_run']=run
    return df

def main():
    w=Writer();w.progress(0,{})
    snap=json.loads(Path('sim/block3/review_snapshot.json').read_text())
    sources=[a for a in snap if a['ledger']['node']=='n03' and 'sim/block3/experiment.py' in a['ledger']['command']]
    extended=[a for a in snap if 'sim/block3/delta.py --shard' in a['ledger']['command']]
    assert len(sources)==192 and len(extended)==1145
    production=sources+extended
    assert all(a['ledger']['status']=='done' and not a['ledger']['flags'] for a in production)
    controls=[];missing=[];error_logs=[]
    for a in snap:
        r=a['ledger'];f=a['files']
        for name,v in f.items():
            if v.get('missing'):missing.append([r['id'],name])
        if f['stdout.log'].get('error_lines'):error_logs.append({'run':r['id'],'lines':f['stdout.log']['error_lines']})
        expected=r.get('expected')
        if expected:
            value=f['result.json']['metrics'][expected['metric']]
            controls.append({'run':r['id'],'metric':expected['metric'],'value':value,'pass':abs(value-expected['value'])<=expected['tolerance']})
    production_ids={a['ledger']['id'] for a in production}
    assert not [m for m in missing if m[0] in production_ids],missing
    assert all(c['pass'] for c in controls),controls
    inventory={'arms_read':len(snap),'production_arms':len(production),'production_status':'all done, no flags',
               'missing_files':missing,'controls':controls,'error_logs':error_logs,
               'failed_qualification':'r7458 intentional pre-implementation import failure; r7547 passed replacement',
               'progress_records':sum(a['files']['progress.jsonl'].get('records',0) for a in snap)}
    w.save(f'final_inventory_{w.run}.json',inventory)
    with ThreadPoolExecutor(max_workers=12) as pool:
        originals=[]
        for i,df in enumerate(pool.map(original,[a['ledger']['id'] for a in sources])):
            originals.append(df)
            if i%24==23:w.progress(.35*(i+1)/len(sources),{'originals_read':i+1})
    old=pd.concat(originals,ignore_index=True).set_index(KEY).sort_index()
    assert len(old)==228000 and old.index.is_unique
    with ThreadPoolExecutor(max_workers=16) as pool:
        extensions=[]
        for i,df in enumerate(pool.map(extension,[a['ledger']['id'] for a in extended])):
            extensions.append(df)
            if i%100==99:w.progress(.35+.45*(i+1)/len(extended),{'extensions_read':i+1})
    ext=pd.concat(extensions,ignore_index=True).set_index(KEY).sort_index()
    assert len(ext)==34015 and ext.index.is_unique
    assert ext.index.isin(old.index).all()
    # Every replacement must preserve the scientific configuration and be a
    # requested extension of an originally slow/unresolved observation.
    previous=old.loc[ext.index]
    assert ((previous.label=='unresolved')|previous.slow).all()
    for col in ['kind','strength','tau','cyclic_share_kappa']:
        if col=='kind':assert (ext[col]==previous[col]).all()
        else:assert np.allclose(ext[col],previous[col],rtol=1e-12,atol=1e-14)
    finished=ext.extension_status=='completed'
    assert (ext.loc[finished,'horizon']>previous.loc[finished,'horizon']).all()
    joined=old.copy()
    replacement=['label','agreement_lower','agreement_upper','slow','horizon','horizon_required','exploitability_E0','regularized_gap_Etau','oscillation_amplitude','l1_distance_final','centered_state_distance_tail_max','final_flow_residual','extension_run','extension_status','growth_factor','c5_growth_confirmed']
    for col in replacement:
        if col not in joined:joined[col]=None
        if col in ext:joined.loc[ext.index,col]=ext[col]
    # BT shard 0 predates agreement_c5; it contains only unresolved BT starts.
    c5=ext.agreement_c5 if 'agreement_c5' in ext else pd.Series(np.nan,index=ext.index)
    use=c5.notna();joined.loc[c5.index[use],'agreement_c5']=c5[use].astype(int)
    # Preserve original neutral decisions even if a numerically identical
    # extension used a slightly different tolerance in its row metadata.
    joined.loc[joined.c5_neutral,'agreement_c5']=0
    out=joined.reset_index()
    w.save(f'final_cells_{w.run}.csv',out)
    original_score=float(old.agreement_lower.mean());extended_score=float(joined.agreement_lower.mean())
    def score(df):
        resolved=(~df.c5_neutral)&(~df.slow)&((df.label!='unresolved')|df.get('c5_growth_confirmed',pd.Series(False,index=df.index)).fillna(False).astype(bool))
        return {'strict':float(df.agreement_c5.mean()),'denominator':len(df),
                'resolved_only':float(df.loc[resolved,'agreement_c5'].mean()) if resolved.any() else None,
                'resolved_count':int(resolved.sum()),'neutral':int(df.c5_neutral.sum()),
                'unresolved_tail':int((df.label=='unresolved').sum()),'slow':int(df.slow.sum())}
    small=out[out.start_size==.001];large=out[out.start_size==1]
    bt=(small.kind=='BT')|((small.kind=='F4')&(small.kappa_target==0));prob=small.kind=='probit'
    btcount=int(small.loc[bt,'unstable'].sum());probcount=int(small.loc[prob,'unstable'].sum())
    windows=[]
    for (k,s,t,draw,lam),g in small[small.kind=='F4'].groupby(['kappa_target','strength','tau','draw','lam']):
        g=g.sort_values('alpha');a=np.log10(g.alpha.to_numpy());ids=np.flatnonzero(g.unstable.to_numpy())
        segs=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1) if len(ids) else []
        widths=[a[v[-1]]-a[v[0]] for v in segs]
        windows.append({'kappa':k,'strength':s,'tau':t,'draw':draw,'lambda':lam,'has_window':bool(len(ids)),
                        'width_log10_lower':float(sum(widths)),
                        'width_log10_upper':float(sum(a[min(v[-1]+1,24)]-a[max(v[0]-1,0)] for v in segs)),
                        'edge_censored':bool(any(v[0]==0 or v[-1]==24 for v in segs)),
                        'kappa_w':float(g.cyclic_share_kappa_w.iloc[0])})
    windows=pd.DataFrame(windows);w.save(f'final_windows_{w.run}.csv',windows)
    per_matrix=windows.groupby(['kappa','strength','tau','draw']).agg(has_window=('has_window','any'),width_log10_lower=('width_log10_lower','max')).reset_index()
    strata=per_matrix.groupby(['kappa','strength','tau']).agg(window_share=('has_window','mean'),matrices=('draw','count'),mean_width_log10_lower=('width_log10_lower','mean')).reset_index()
    w.save(f'final_window_shares_{w.run}.csv',strata)
    pooled=per_matrix[per_matrix.tau==.05].groupby(['kappa','draw']).has_window.any().groupby('kappa').mean()
    hit=windows[(windows.tau==.05)&windows.has_window]
    star=float(hit.kappa.min()) if len(hit) else None
    status_counts=ext.extension_status.value_counts().to_dict()
    read={'evidence_run':w.run,'production_arms':len(production),'original_arms':192,'extension_arms':1145,
          'spectral_cells':len(small),'trajectory_starts':len(out),'extended_starts':len(ext),
          'bt_window_cells':btcount,'bt_spectral_cells':int(bt.sum()),'probit_window_cells':probcount,'probit_spectral_cells':int(prob.sum()),
          'original_both_start_agreement':original_score,'extended_both_start_agreement':extended_score,
          'small_start_c5':score(small),'large_start_c5':score(large),'extension_status_counts':status_counts,
          'kappa_star':star,'window_share_by_kappa_tau005_any_strength':{str(k):float(v) for k,v in pooled.items()},
          'pending_score_spec':'Plan still points at pending_audit/r7187; replace it using this raw-cell read, not a median of unequal arms.',
          'p03a_holds':btcount==0,'p03b_holds':probcount==0,'p03c_holds_small_c5':score(small)['strict']>=.95,
          'p03c_holds_both_start_original_unit':extended_score>=.95,
          'scope':'population seed-0 matrix ensemble, fixed finite grid; no inference of stability for every positive alpha'}
    w.save(f'final_review_{w.run}.json',read)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(5.5,3.5))
    for strength in [.5,1,2]:
        g=strata[(strata.tau==.05)&(strata.strength==strength)]
        ax.plot(g.kappa,g.window_share,marker='o',label=f'strength {strength:g}')
    ax.set(xlabel='Cyclic share kappa',ylabel='Fraction of 20 matrices with an unstable window',ylim=(-.03,1.03));ax.legend();fig.tight_layout()
    fd=w.out/'shared/figures';fd.mkdir(parents=True,exist_ok=True)
    for fmt in ['png','pdf']:
        dest=fd/f'block3_final_{w.run}.{fmt}';fig.savefig(dest,dpi=180);w.upload(dest)
        if w.bucket is not None:w.bucket.blob(w.prefix+'/keep/figures/'+dest.name).upload_from_filename(str(dest))
    w.finish({'bt_window_cells':btcount,'probit_window_cells':probcount,'label_agreement':score(small)['strict'],
              'label_agreement_both_starts':extended_score,'kappa_star':star},read)
    print(json.dumps(read,indent=2),flush=True)

if __name__=='__main__':main()
