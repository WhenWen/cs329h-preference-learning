"""Nested CV and exact tabular controls. All numerical work is remote."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sim.n21 import experiment as E
from sim.n21.model import fit,logprob,probabilities,scores,FAMILIES,REGS

def aggregate(df,items):
    ids={x:i for i,x in enumerate(items)}
    a=df.a.map(ids).to_numpy(); b=df.b.map(ids).to_numpy()
    c=df[['win','loss','tie']].to_numpy(float).copy()
    swap=a>b; c[swap,:2]=c[swap,1::-1]
    lo=np.minimum(a,b); hi=np.maximum(a,b)
    n=len(items); keys=lo*n+hi
    unique,inv=np.unique(keys,return_inverse=True)
    count=np.zeros((len(unique),3))
    np.add.at(count,inv,c)
    return unique//n,unique%n,count

def masks(df,scheme,fold,column='outer',strict=False):
    test=df[f'{column}_{scheme}'].to_numpy()==fold; train=~test
    if strict:
        other='rater' if scheme=='prompt' else 'prompt'
        train &= ~df[other].isin(set(df.loc[test,other])-set([''])).to_numpy()
    if not test.any() or not train.any(): raise ValueError(f'Empty {column} partition: {scheme}, {fold}, strict={strict}')
    assert not set(df.loc[train,scheme])&set(df.loc[test,scheme])
    return train,test

def candidate(task):
    n,d,reg,folds=task
    ll=0.; total=0.; fits=[]
    for tr,va in folds:
        i,j,c=tr; u,v,t=va
        f=fit(n,d,i,j,c,reg)
        fits.append({k:x for k,x in f.items() if k!='x'})
        if not f['success']:return dict(d=d,reg=reg,eligible=False,fits=fits)
        ll+=float((t*logprob(f['x'],n,d,u,v)).sum());total+=float(t.sum())
    return dict(d=d,reg=reg,eligible=True,inner_ll=ll/total,fits=fits)

def select(table,dims):
    eligible=[r for r in table if r['eligible'] and r['d'] in dims]
    if not eligible:raise RuntimeError(f'No qualified inner fits at dimensions {dims}')
    # stable tie breaker favors lower dimension, then stronger shrinkage
    return max(eligible,key=lambda r:(r['inner_ll'],-r['d'],r['reg']))

def fetch_source(dataset):
    manifest=json.loads(Path(f'sim/n21/frozen/{dataset}.json').read_text())
    source=E.outdir()/'source.parquet';E.download(manifest['data_uri'],source)
    if E.digest(source)!=manifest['data_sha256']:raise ValueError('Frozen source digest mismatch')
    split=E.outdir()/'splits.json';E.download(manifest['split_uri'],split)
    if E.digest(split)!=manifest['split_sha256']:raise ValueError('Frozen split digest mismatch')
    df=pd.read_parquet(source); groups=json.loads(split.read_text())
    for scheme,mapping in groups.items():
        for level in ['outer','inner']:
            wanted=df[scheme].map(lambda g:mapping[g][level]).to_numpy()
            if not np.array_equal(wanted,df[f'{level}_{scheme}']):raise ValueError('Assignment mismatch')
    return manifest,df

def shared(manifest):
    pre=manifest['data_uri'].split('/keep/')[0]
    return pre.rsplit('-r',1)[0]+'-n21-j0571-shared'

def outer(a):
    manifest,df=fetch_source(a.dataset)
    E.progress(.05,dataset=a.dataset,scheme=a.scheme,fold=a.fold)
    tr,te=masks(df,a.scheme,a.fold,strict=a.strict)
    train=df[tr].copy(); test=df[te].copy();items=manifest['items'];n=len(items)
    inner=[]
    for k in range(3):
        it,iv=masks(train,a.scheme,k,column='inner',strict=a.strict)
        inner.append((aggregate(train[it],items),aggregate(train[iv],items)))
    tasks=[(n,d,reg,inner) for d in [0,2,4,8] for reg in REGS]
    with ProcessPoolExecutor(a.jobs) as pool: table=list(pool.map(candidate,tasks))
    E.progress(.65,inner_candidates=len(table),qualified=sum(r['eligible'] for r in table))
    chosen={'bt':select(table,[0]),'best_cyclic':select(table,[2,4,8])}
    chosen.update({name:select(table,dims) for name,dims in FAMILIES.items()})
    fits={}; predictions={}; fulltrain=aggregate(train,items)
    for name,c in chosen.items():
        key=(c['d'],c['reg'])
        if key not in fits:
            f=fit(n,*key[:1],*fulltrain,key[1])
            if not f['success']:raise RuntimeError(f'Outer refit not converged: {key} {f["gradient"]}')
            fits[key]=f
        predictions[name]=fits[key]
    ids={x:i for i,x in enumerate(items)}
    i=test.a.map(ids).to_numpy(); j=test.b.map(ids).to_numpy()
    counts=test[['win','loss','tie']].to_numpy(float);total=counts.sum(1)
    rows=pd.DataFrame({'group':test[a.scheme].to_numpy(),'votes':total})
    for name,f in predictions.items():
        lp=logprob(f['x'],n,f['d'],i,j)
        rows[name]=(counts*lp).sum(1)
        rows[name+'_correct']=counts[np.arange(len(counts)),lp.argmax(1)]
    grouped=rows.groupby('group',sort=True).sum().reset_index()
    seen=set(train.a)|set(train.b)
    unseen=~(test.a.isin(seen)&test.b.isin(seen))
    other='rater' if a.scheme=='prompt' else 'prompt'
    meta=dict(dataset=a.dataset,scheme=a.scheme,fold=a.fold,strict=a.strict,scope='generating-model level',
        data_sha256=manifest['data_sha256'],split_sha256=manifest['split_sha256'],
        train_votes=float(train[['win','loss','tie']].to_numpy().sum()),test_votes=float(total.sum()),
        test_groups=len(grouped),cold_start_vote_share=float(total[unseen].sum()/total.sum()),
        named_group_overlap=0,other_group_overlap=len((set(train[other])&set(test[other]))-set([''])),
        chosen=chosen,inner_table=table,
        fits={str(key):{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in f.items()} for key,f in fits.items()},
        label_agreement=float(grouped.best_cyclic_correct.sum()/grouped.votes.sum()),
        gain_per_vote=float((grouped.best_cyclic-grouped.bt).sum()/grouped.votes.sum()))
    # Fitted cyclic score energy, descriptive; not a population-cycle significance test.
    f=predictions['best_cyclic'];u,v=np.triu_indices(n,1);s=scores(f['x'],n,f['d'],u,v)
    B=np.eye(n)[u]-np.eye(n)[v]; residual=s-B@np.linalg.lstsq(B,s,rcond=None)[0]
    kappa=float(np.dot(residual,residual)/max(np.dot(s,s),1e-30))
    tag=f'{a.dataset}__{a.scheme}__{a.fold}'+('__strict' if a.strict else '')
    gp=E.outdir()/(tag+'.parquet');grouped.to_parquet(gp,index=False)
    mp=E.outdir()/(tag+'.json');E.write(mp,meta)
    pre=shared(manifest)+'/folds/'+tag
    E.upload(gp,pre+'.parquet');E.upload(mp,pre+'.json')
    E.result(dict(dataset=a.dataset,scheme=a.scheme,fold=a.fold,gain_per_vote=meta['gain_per_vote'],
                  label_agreement=meta['label_agreement'],outer_fit_pass=1),{'cyclic_share_kappa':kappa})
    E.progress(1.,gain_per_vote=meta['gain_per_vote'])

def control(a):
    import unittest
    suite=unittest.defaultTestLoader.discover('tests',pattern='n21_check.py')
    r=unittest.TextTestRunner(verbosity=2).run(suite)
    if not r.wasSuccessful():raise RuntimeError('Numerical method tests failed')
    rows=[]
    for n in [3,5,9]:
        P=np.full((n,n),.5)
        for i in range(n):
            for k in range(1,(n+1)//2):P[i,(i+k)%n]=.7;P[(i+k)%n,i]=.3
        u,v=np.triu_indices(n,1);p=P[u,v];c=np.column_stack([p,1-p,p*0])
        for d in [0,2,4,8]:
            f=fit(n,d,u,v,c,0)
            error=float(np.max(abs(probabilities(f['x'],n,d,u,v)[:,0]-p)))
            rows.append(dict(family='F1',n=n,d=d,error=error,gradient=f['gradient'],success=f['success']))
    u,v=np.triu_indices(3,1);p=np.array([.6,.2,.8]);c=np.column_stack([p,1-p,p*0])
    for d in [0,2,4,8]:
        f=fit(3,d,u,v,c,0)
        error=float(np.max(abs(probabilities(f['x'],3,d,u,v)[:,0]-p)))
        rows.append(dict(family='F2',n=3,d=d,error=error,gradient=f['gradient'],success=f['success']))
    E.write(E.outdir()/'method-control.json',dict(label='tabular method check, not Zhang Table 1 reproduction',rows=rows))
    full=[r for r in rows if r['d']==8]; low=[r for r in rows if r['d']==2 and r['n']==3]
    ok=all(r['success'] and r['error']<=1e-3 for r in full+low) and all(r['error']>.01 for r in rows if r['d']==0)
    if not ok:raise RuntimeError('Full-rank recovery or BT separation failed')
    design=[]
    for file in sorted(Path('sim/n21/frozen').glob('*.json')):
        if file.stem.endswith('-responses'): continue
        manifest,df=fetch_source(file.stem)
        for scheme in manifest['schemes']:
            for strict in [True]:
                for fold in range(5):
                    row=dict(dataset=file.stem,scheme=scheme,strict=strict,fold=fold)
                    try:
                        tr,te=masks(df,scheme,fold,strict=strict)
                        train=df[tr]
                        row['train_votes']=float(train[['win','loss','tie']].to_numpy().sum())
                        row['inner_train_votes']=[]
                        for k in range(3):
                            it,iv=masks(train,scheme,k,column='inner',strict=strict)
                            row['inner_train_votes'].append(float(train.loc[it,['win','loss','tie']].to_numpy().sum()))
                        row['eligible']=True
                    except ValueError as exc:
                        row['eligible']=False;row['reason']=str(exc)
                    design.append(row)
    E.write(E.outdir()/'design-report.json',dict(folds=design))
    E.result(dict(method_control_pass=1,full_rank_max_probability_error=max(x['error'] for x in full),tests_passed=r.testsRun,design_folds=len(design)))
    E.progress(1.,method_control_pass=1)

def read(a):
    E.progress(0.,stage='read model-level folds')
    registry=json.loads(Path(a.registry).read_text()); allresults=[]
    for spec in registry['comparisons']:
        frames=[];metas=[]
        for fold in range(5):
            tag=f'{spec["dataset"]}__{spec["scheme"]}__{fold}'+('__strict' if spec['strict'] else '')
            stem=registry['shared_prefix']+'/folds/'+tag
            gp=E.outdir()/(tag+'.parquet');mp=E.outdir()/(tag+'.json')
            E.download(stem+'.parquet',gp);E.download(stem+'.json',mp)
            metas.append(json.loads(mp.read_text()));frames.append(pd.read_parquet(gp))
        data=pd.concat(frames,ignore_index=True)
        if data.group.duplicated().any():raise ValueError('Held-out groups occurred in multiple outer folds')
        for name in ['best_cyclic',*FAMILIES]:
            gain=(data[name]-data.bt).to_numpy();votes=data.votes.to_numpy(); rng=np.random.default_rng(0)
            estimates=[]
            for k in range(2000):
                ix=rng.integers(0,len(data),len(data)); estimates.append(float(gain[ix].sum()/votes[ix].sum()))
            lo,hi=np.quantile(estimates,[.025,.975])
            allresults.append(dict(**spec,model=name,gain_per_vote=float(gain.sum()/votes.sum()),ci_low=float(lo),ci_high=float(hi),
                bootstrap_positive_fraction=float(np.mean(np.array(estimates)>0)),groups=len(data),votes=float(votes.sum()),
                fold_signs=[int(np.sign((f[name]-f.bt).sum())) for f in frames],
                cold_start_vote_share=float(sum(m['cold_start_vote_share']*m['test_votes'] for m in metas)/votes.sum())))
    if not allresults:raise RuntimeError('No qualified results')
    table=pd.DataFrame(allresults);table.to_csv(E.outdir()/'heldout-gains.csv',index=False)
    # Strict scheme is the q0069 primary; R6 is not a human dataset.
    primary=table[(table.model=='best_cyclic')&(table.dataset!='r6')&table.strict].copy()
    primary=primary[[row.scheme==registry['primary_scheme'].get(row.dataset) for row in primary.itertuples()]]
    expected=set(registry['primary_datasets']); complete=set(primary.dataset)==expected
    lower_bound=int((primary.ci_low>0).sum())
    count=lower_bound if complete or lower_bound>=2 else None
    E.write(E.outdir()/'summary.json',dict(results=allresults,primary_complete=complete,
        datasets_positive_heldout_gain_ci_above_0=count,positive_dataset_count_lower_bound=lower_bound,missing_primary=sorted(expected-set(primary.dataset)),
        qualification='Incomplete evidence can establish the at-least-two prediction from a positive lower bound, but cannot refute it. Bootstrap fractions are not calibrated posterior probabilities.'))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plot=table[table.model=='best_cyclic'].copy();y=np.arange(len(plot))
    fig,ax=plt.subplots(figsize=(8,max(3,.3*len(plot))))
    ax.hlines(y,plot.ci_low,plot.ci_high,color='#0072B2');ax.plot(plot.gain_per_vote,y,'o',color='#0072B2')
    ax.set_yticks(y,[f'{r.dataset}/{r.scheme}{" strict" if r.strict else ""}' for r in plot.itertuples()]);ax.axvline(0,color='gray',lw=1)
    ax.set_xlabel('Held-out log-likelihood gain per vote (nats), 95% group bootstrap');fig.tight_layout()
    for ext in ['pdf','png']:fig.savefig(E.outdir()/('heldout-gains.'+ext),dpi=180)
    E.result(dict(datasets_positive_heldout_gain_ci_above_0=count,primary_complete=complete,comparisons=len(allresults)))
    E.progress(1.,comparisons=len(allresults))
