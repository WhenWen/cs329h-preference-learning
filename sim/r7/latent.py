"""n18b: held-out spectral annotator clusters and direct BT mixture fits.

Model-pair aggregation is a cross-prompt test, not a per-prompt R7 conclusion.
Exact-comparison features never substitute different responses on one prompt.
All fitting, clustering, resampling, and plotting runs on Iris CPU hosts.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit, ndtr, logsumexp, log_softmax
from . import data as D, stats as S
from .experiment import clean, figure
from sim.r2.latent import Mixture, optimize


def digest(x):
    return hashlib.sha256(str(x).encode()).hexdigest()[:20]


def load(dataset):
    if dataset == 'summarize':
        df=D.summarize_comparisons(); who='worker'; context='post'
    elif dataset == 'axis':
        df=D.summarize_axis_votes(); df=df[df.criterion=='overall']; who='worker'; context='post'
    elif dataset == 'multipref':
        df=D.multipref_votes(); df=df[df.aspect=='overall']; who='evaluator'; context='prompt'
    elif dataset == 'prism':
        df=D.prism_votes(); who='user'; context='conversation'
    else: raise ValueError(dataset)
    missing=df[who].isna() | df[who].astype(str).str.strip().eq('')
    audit={'source':D.SOURCES['summarize' if dataset=='axis' else dataset],
           'raw_rows':len(df),'missing_annotator_rows':int(missing.sum()),
           'self_comparisons':int((df.a==df.b).sum())}
    df=df[(~missing)&(df.a!=df.b)].copy()
    df['annotator']=df[who].astype(str)
    # MultiPref evaluator namespaces may overlap across expert/crowd pools.
    if dataset=='multipref': df['annotator']=df['pool'].astype(str)+':'+df.annotator
    df['context']=df[context].astype(str)
    df['cluster']=df['context']
    df=df.reset_index(drop=True)
    return df,audit


def split_contexts(df, seed, minimum):
    """Disjoint prompts/conversations; one global split, never a vote split."""
    if df.context.isna().any(): raise ValueError('Missing context identity before splitting')
    keys=sorted(df.context.unique())
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(keys)); train_keys={keys[i] for i in order[:len(keys)//2]}
    train=df[df.context.isin(train_keys)].copy(); test=df[~df.context.isin(train_keys)].copy()
    nt=train.groupby('annotator').size(); nv=test.groupby('annotator').size()
    keep=sorted(set(nt[nt>=minimum].index)&set(nv[nv>=minimum].index))
    audit={'raw_annotators':df.annotator.nunique(),'eligible_annotators':len(keep),
           'raw_votes':len(df),'train_contexts':train.context.nunique(),
           'test_contexts':test.context.nunique(),'minimum_votes_each_half':minimum,
           'split_seed':seed,'split_hash':digest('|'.join(sorted(train_keys)))}
    train=train[train.annotator.isin(keep)].copy(); test=test[test.annotator.isin(keep)].copy()
    audit.update(train_votes=len(train),test_votes=len(test))
    if len(keep)<4: raise ValueError(f'Too few repeated annotators for a held-out test: {audit}')
    return train,test,audit


def comparison_columns(df, representation):
    if representation=='exact':
        if 'ta' in df and 'tb' in df:
            a=df.ta.astype(str).to_numpy(); b=df.tb.astype(str).to_numpy()
            prefix=df.context.astype(str).to_numpy()
        elif 'comparison' in df:
            a=df.a.astype(str).to_numpy(); b=df.b.astype(str).to_numpy()
            prefix=df.comparison.astype(str).to_numpy()
        else: raise ValueError('Exact response identities unavailable for this dataset')
    else:
        a=df.a.astype(str).to_numpy(); b=df.b.astype(str).to_numpy()
        prefix=np.full(len(df),'model-pair')
    swap=a>b
    cols=[json.dumps([p,x,y],separators=(',',':')) for p,x,y in zip(prefix,np.where(swap,b,a),np.where(swap,a,b))]
    return cols,np.where(swap,1-df.y.to_numpy(float),df.y.to_numpy(float))


def spectral(train, k, representation, seed):
    cols,y=comparison_columns(train,representation)
    col, names=pd.factorize(np.asarray(cols),sort=True); row, users=pd.factorize(train.annotator,sort=True)
    shape=(len(users),len(names))
    count=coo_matrix((np.ones(len(y)),(row,col)),shape=shape).tocsr()
    total=coo_matrix((2*y-1,(row,col)),shape=shape).tocsr()
    present=count.copy(); present.data[:]=1
    avg=total.multiply(count.power(-1))
    # Remove comparison difficulty using TRAIN labels only. Missing cells stay absent.
    means=np.asarray(total.sum(axis=0)).ravel()/np.asarray(count.sum(axis=0)).ravel()
    residual=(avg-present.multiply(means)).tocsr()
    norms=np.sqrt(np.asarray(residual.multiply(residual).sum(axis=1)).ravel())
    cosine=(residual@residual.T).toarray()/np.maximum(norms[:,None]*norms[None,:],1e-12)
    overlap=(present@present.T).toarray()
    similarity=(1+np.clip(cosine,-1,1))/2 * overlap/(overlap+5.)
    similarity[(norms<=1e-12),:]=0; similarity[:,(norms<=1e-12)]=0
    np.fill_diagonal(similarity,0)
    components,cc=connected_components(similarity>0,directed=False)
    counts=np.bincount(cc); keep=np.flatnonzero(cc==counts.argmax())
    if len(keep)<max(k*2,4):
        raise ValueError(f'Insufficient connected agreement overlap: largest={len(keep)}, k={k}')
    a=similarity[np.ix_(keep,keep)]; degree=a.sum(axis=1)
    norm=a/np.sqrt(degree[:,None]*degree[None,:])
    vals,vec=eigh(norm,subset_by_index=[len(keep)-k,len(keep)-1])
    vec=vec/np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-12)
    candidates=[]
    for restart in range(16):
        centers,labels=kmeans2(vec,k,minit='++',iter=100,seed=seed+restart)
        if len(np.unique(labels))==k:
            candidates.append((float(np.square(vec-centers[labels]).sum()),labels))
    if not candidates: raise ValueError('Spectral kmeans did not produce k nonempty clusters')
    labels=min(candidates,key=lambda t:t[0])[1]
    audit={'representation':representation,'columns':len(names),'annotators_before_graph':len(users),
           'connected_components':components,'largest_component':len(keep),
           'retained_annotator_fraction':len(keep)/len(users),'cluster_count':k,
           'cluster_sizes':np.bincount(labels,minlength=k).tolist(),'embedding_eigenvalues':vals.tolist(),
           'overlap_edges':int(np.count_nonzero(np.triu(overlap,1))),
           'affinity':'(1+cosine(pair-centered outcomes))/2 * shared_columns/(shared_columns+5)',
           'comparison_scope':'identical responses' if representation=='exact' else 'model pairs across contexts'}
    return dict(zip(users[keep],map(int,labels))),audit


def to_model(df, items, users):
    ui={u:i for i,u in enumerate(users)}; ii={x:i for i,x in enumerate(items)}
    u=df.annotator.map(ui).to_numpy(); a=df.a.map(ii).to_numpy(); b=df.b.map(ii).to_numpy()
    if pd.isna(a).any() or pd.isna(b).any() or pd.isna(u).any(): raise ValueError('Unseen model or annotator')
    y=df.y.to_numpy(float)
    # Fractional ties are two half-weight Bernoulli observations in ONE voter.
    tie=y==.5
    rows=pd.DataFrame({'u':np.r_[u,u[tie]],'i':np.r_[a,a[tie]],'j':np.r_[b,b[tie]],
                       'y':np.r_[np.where(tie,1,y),np.zeros(tie.sum())],
                       'w':np.r_[np.where(tie,.5,1),np.full(tie.sum(),.5)]})
    rows=rows.groupby(['u','i','j','y'],as_index=False).w.sum()
    return Mixture(rows.u,rows.i,rows.j,rows.y,rows.w,np.ones(len(users)),len(items))


def predict(train_model,test_model,x,k):
    alpha,r=train_model.unpack(x,k)
    posterior=train_model.posterior(alpha,r)
    return np.sum(posterior[:,test_model.unit]*expit(r[:,test_model.i]-r[:,test_model.j]),axis=0)


def fit_job(job):
    model,k,x,budget=job
    return optimize(model,k,x,deadline=time.time()+budget)


def mixture(train,test,labels,k,restarts,workers,budget,seed):
    users=sorted(set(train.annotator)&set(test.annotator))
    train=train[train.annotator.isin(users)].copy(); test=test[test.annotator.isin(users)].copy()
    items=sorted(set(train.a)|set(train.b)); allowed=test.a.isin(items)&test.b.isin(items)
    unseen=int((~allowed).sum()); test=test[allowed].copy()
    if test.empty: raise ValueError('No test votes on training items')
    m=to_model(train,items,users); v=to_model(test,items,users)
    baseline=optimize(m,1,np.zeros(m.size(1)),deadline=time.time()+budget)
    if not baseline['converged']: raise RuntimeError('Baseline BT optimizer failed convergence')
    _,base_r=m.unpack(baseline['x'],1)
    start=np.repeat(base_r,k,axis=0)
    for c in range(k):
        sub=train[train.annotator.map(labels)==c]
        if len(sub):
            mm=to_model(sub,items,users)
            f=optimize(mm,1,np.zeros(mm.size(1)),deadline=time.time()+min(60,budget))
            if f['converged']: start[c]=mm.unpack(f['x'],1)[1][0]
    rng=np.random.default_rng(seed); jobs=[]
    proportions=np.bincount([labels[u] for u in users],minlength=k)/len(users)
    for n in range(restarts):
        r=start if n==0 else base_r+rng.normal(0,1.5,(k,len(items)))
        jobs.append((m,k,m.pack(np.log(np.maximum(proportions,1e-8)),r),budget))
    if workers>1:
        with ProcessPoolExecutor(max_workers=min(workers,restarts)) as ex: fits=list(ex.map(fit_job,jobs))
    else: fits=list(map(fit_job,jobs))
    converged=[f for f in fits if f['converged']]
    if not converged: raise RuntimeError('No direct mixture start met gradient/relative-change tolerances')
    best=min(converged,key=lambda f:f['loss']); p=np.clip(predict(m,v,best['x'],k),1e-12,1-1e-12)
    p0=np.clip(predict(m,v,baseline['x'],1),1e-12,1-1e-12)
    ll=-(v.y*np.log(p)+(1-v.y)*np.log1p(-p))
    ll0=-(v.y*np.log(p0)+(1-v.y)*np.log1p(-p0))
    def brief(f): return {a:b for a,b in f.items() if a!='x'}
    metrics={'mixture_k':k,'mixture_converged_starts':len(converged),
             'mixture_gradient_norm':best['gradient_norm'],'mixture_relative_change':best['relative_change'],
             'mixture_train_loss':best['loss'],'bt_train_loss':baseline['loss'],
             'mixture_test_log_loss':float(v.wt@ll/v.N),'bt_test_log_loss':float(v.wt@ll0/v.N),
             'mixture_test_gain':float(v.wt@(ll0-ll)/v.N),
             'unseen_model_test_votes':unseen,'mixture_test_votes':v.N}
    return {'metrics':metrics,'fits':[brief(f) for f in fits],'baseline':brief(baseline),
            'best_parameters':best['x'],'items':items,
            'heldout_loss_differences_by_annotator':np.bincount(v.unit,v.wt*(ll0-ll),minlength=len(users)),
            'heldout_votes_by_annotator':np.bincount(v.unit,v.wt,minlength=len(users))}


def synthetic(seed=0,homogeneous=False):
    rng=np.random.default_rng(seed); rows=[]
    utilities=np.array([np.roll([2.5,0,-2.5],z) for z in range(3)])
    for w in range(90):
        z=w%3
        for c in range(80):
            for a,b in [(0,1),(0,2),(1,2)]:
                r=utilities[0 if homogeneous else z]
                y=float(rng.random()<expit(r[a]-r[b]))
                rows.append(dict(annotator=str(w),context=str(c),cluster=str(c),
                                 a=str(a),b=str(b),ta=str(a),tb=str(b),y=y,truth=z))
    return pd.DataFrame(rows)


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(obj),indent=2,allow_nan=False)+'\n')


def run(args):
    out=Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True,exist_ok=True)
    runid=os.environ.get('LOOP_RUN_ID','check'); dest=out/'results'/'18b'/runid
    dest.mkdir(parents=True,exist_ok=True); t0=time.time()
    def progress(f,metrics):
        with (out/'progress.jsonl').open('a') as stream:
            stream.write(json.dumps({'fraction':float(f),'metrics':clean(metrics)})+'\n')
        print(json.dumps(clean({'fraction':f,**metrics})),flush=True)
    progress(0,{'stage':'load'})
    if args.dataset.startswith('synthetic'):
        df=synthetic(args.seed,args.dataset.endswith('null')); source={'source':'synthetic rotated BT'}
    else: df,source=load(args.dataset)
    train,test,split=split_contexts(df,args.seed,args.min_user_votes)
    labels,audit=spectral(train,args.k,args.representation,args.seed)
    train=train[train.annotator.isin(labels)].copy(); test=test[test.annotator.isin(labels)].copy()
    test['latent']=test.annotator.map(labels); test['cluster']=test.context
    # Full annotator blocks: exact equal SIZE in annotators, not in vote counts.
    test['perm_block']=test.annotator
    progress(.1,{'stage':'score','annotators':len(labels),'train_votes':len(train),'test_votes':len(test)})
    write(dest/'audit.json',{'versions':{p:importlib.metadata.version(p) for p in ['numpy','scipy','pandas','networkx','huggingface-hub']},'source':source,'split':split,'spectral':audit,
          'train_votes_retained':len(train),'test_votes_retained':len(test),
          'assignments':{digest(u):c for u,c in labels.items()}})
    res=S.partition_analysis(test,'latent',min_votes=args.min_votes,seed=args.seed,
        null=args.null,matched=args.matched,boot=args.boot,boot_null=args.boot_null,
        boot_matched=args.boot_matched,workers=args.workers,decision_null=32,
        progress=lambda f,m:progress(.1+.65*f,m),perms=args.perms,block='perm_block')
    write(dest/'analysis.json',res)
    if res.get('supported_groups',0)<2 or not np.isfinite(res.get('heterogeneity_gain_vs_random',np.nan)):
        raise RuntimeError('No qualified contrast: fewer than two supported clusters or no random splits')
    if res.get('bootstrap_replicates',0)<.9*args.boot or res.get('random_split_permutations',0)<.9*args.perms:
        raise RuntimeError('More than 10% of bootstrap/random-split replicates unsupported')
    metrics={key:res[key] for key in ['heterogeneity_gain_vs_random','heterogeneity_gain_vs_random_ci_low',
        'heterogeneity_gain_vs_random_ci_high','bootstrap_standard_error','random_split_gain_mean',
        'random_split_gain_sd','random_split_permutations','group_kappa_mean','pooled_matched_kappa_mean',
        'group_kappa_excess_mean','pooled_matched_kappa_excess_mean','supported_groups']}
    metrics.update(dataset=args.dataset,k=args.k,representation=args.representation,
        raw_heterogeneity_gain=res['heterogeneity_gain'],heterogeneity_gain=res['heterogeneity_gain_vs_random'],
        pooled_kappa=res['pooled'].get('kappa'),train_votes=len(train),test_votes=len(test),
        annotators=len(labels),coverage=audit['retained_annotator_fraction'])
    # Transparent working prior: N(-.0012566,.01^2) gives 45% prior mass >0,
    # reflecting parent uncertainty around effects of a few thousandths.
    se2=res['bootstrap_standard_error']**2+res['random_split_gain_sd']**2/res['random_split_permutations']
    var=1/(1/.01**2+1/max(se2,1e-18)); mean=var*(-.001256613/.01**2+metrics['heterogeneity_gain']/max(se2,1e-18))
    metrics.update(posterior_positive_conditional=float(ndtr(mean/np.sqrt(var))),
        posterior_above_003_conditional=float(ndtr((mean-.003)/np.sqrt(var))))
    if args.fit_mixture:
        progress(.8,{'stage':'direct_mixture'})
        fit=mixture(train,test,labels,args.k,args.restarts,args.workers,args.fit_budget,args.seed)
        write(dest/'mixture.json',fit); metrics.update(fit['metrics'])
    pd.DataFrame(res['groups']).to_csv(dest/'groups.csv',index=False)
    pd.DataFrame(res['support']).to_csv(dest/'support.csv',index=False)
    pd.DataFrame([metrics]).to_csv(dest/'metrics.csv',index=False)
    figure(res['groups'],dest/'kappa',f'{args.dataset}, k={args.k}, held-out contexts')
    state={key:None for key in ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude']}
    state['cyclic_share_kappa']=res['pooled'].get('kappa')
    notes={'claim_type':'measured','scope':'cross-context model-level cyclicity; not per-prompt causal heterogeneity',
           'uncertainty':'context bootstrap conditional on learned clusters; does not include reclustering uncertainty',
           'state_note':'No dynamics in n18b; dynamics state variables are inapplicable.',
           'prediction_metric':'raw held-out gain minus whole-annotator random-split mean',
           'multiplicity':'k=2..5 and representations are separate arms; do not treat the largest positive point estimate as decisive.',
           'prior':'N(-0.001256613, 0.01^2); prior Pr(gain>0)=0.45, conditional Gaussian approximation'}
    result={'metrics':metrics,'state':state,'cost':0.,'tracking_url':None,
            'wall_seconds':time.time()-t0,'notes':notes}
    write(dest/'result.json',result); write(out/'result.json',result)
    progress(1,metrics)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',required=True,choices=['summarize','axis','multipref','prism','synthetic-planted','synthetic-null'])
    p.add_argument('--k',type=int,required=True,choices=[2,3,4,5])
    p.add_argument('--representation',choices=['exact','model-pair'],default='model-pair')
    p.add_argument('--seed',type=int,default=0); p.add_argument('--min-user-votes',type=int,default=4)
    p.add_argument('--min-votes',type=int,default=25); p.add_argument('--workers',type=int,default=16)
    p.add_argument('--boot',type=int,default=256); p.add_argument('--perms',type=int,default=200)
    p.add_argument('--null',type=int,default=512); p.add_argument('--matched',type=int,default=128)
    p.add_argument('--boot-null',type=int,default=128); p.add_argument('--boot-matched',type=int,default=32)
    p.add_argument('--fit-mixture',action='store_true'); p.add_argument('--restarts',type=int,default=4)
    p.add_argument('--fit-budget',type=float,default=600)
    args=p.parse_args(); run(args)

if __name__=='__main__': main()
