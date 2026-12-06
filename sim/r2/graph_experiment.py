"""Revised n10: per-group observed graphs, matched pooled votes, joint bootstrap."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import unittest
import numpy as np
import pandas as pd
import networkx as nx
from scipy.special import logit,ndtr
from .experiment import write_json,progress,publish,hash_json,clean
from .graph_data import download_merged,RELEASES
from .graph import Graph,contrast
from .core import fit_bt,fit_mixture,cross_entropy

CONTEXT=None

def bucket_blob(prefix,relative):
    from google.cloud import storage
    if not prefix.startswith('gs://'): raise ValueError('R2 cache must use the CPU-readable GCS store')
    bucket,*parts=prefix[5:].split('/')
    return storage.Client().bucket(bucket).blob('/'.join(parts).rstrip('/')+'/'+relative)

def restore(out,relative,prefix):
    path=out/relative
    if path.exists(): return True
    if prefix:
        blob=bucket_blob(prefix,relative)
        if blob.exists():
            path.parent.mkdir(parents=True,exist_ok=True); blob.download_to_filename(str(path)); return True
    return False

def load_data(out,args):
    prefix=args.cache_prefix or os.environ.get('LOOP_GCS_DIR','')
    if restore(out,'results/10/merged_source.json',prefix) and restore(out,'keep/merged_votes.parquet',prefix):
        provenance=json.loads((out/'results/10/merged_source.json').read_text())
        expected={k:v[1] for k,v in RELEASES.items()}
        if {k:v['revision'] for k,v in provenance['releases'].items()}!=expected:
            raise RuntimeError('Cache source revision mismatch')
        df=pd.read_parquet(out/'keep/merged_votes.parquet'); return df,provenance['models'],provenance
    return download_merged(out)

def all_counts(df,n):
    c=np.zeros((n,n,3),np.int64)
    np.add.at(c,(df.i.to_numpy(),df.j.to_numpy(),df.outcome.to_numpy()),1)
    return c

def main_matrix(df,models):
    c=all_counts(df,len(models)); totals=c.sum(axis=2); total=totals+totals.T
    graph=nx.from_numpy_array(total>=50)
    # R1: largest complete set, then greatest total battles; lexical final tie break.
    selected=min((sorted(x) for x in nx.find_cliques(graph)),
                 key=lambda x:(-len(x),-float(total[np.ix_(x,x)].sum()),x))
    i,j=np.triu_indices(len(selected),1); edges=np.array(selected)[np.stack([i,j],axis=1)]
    counts=c[edges[:,0],edges[:,1]]
    g=Graph.build([models[k] for k in selected],np.stack([i,j],axis=1),counts.sum(axis=1))
    w,n=g.matrices(counts); p=np.divide(w,n,out=np.full_like(w,.5),where=n>0)
    h=hashlib.sha256(); h.update('\n'.join(g.models).encode()); h.update(np.round(w,3).tobytes()); h.update(n.tobytes())
    return g,counts,{'models':g.models,'W':w,'N':n,'P':p,'edge_logits':g.logits(counts),
                    'hash_r1_format':h.hexdigest()[:16]}

def pooled_graph(df,models):
    counts=all_counts(df,len(models)); edges=np.argwhere(counts.sum(axis=2)>=50)
    nodes=sorted(set(edges.ravel().tolist())); remap={node:k for k,node in enumerate(nodes)}
    local=np.array([[remap[i],remap[j]] for i,j in edges],int)
    c=counts[edges[:,0],edges[:,1]]
    return Graph.build([models[k] for k in nodes],local,c.sum(axis=1)),c

def prepare_groups(df,models):
    n=len(models); globalc=all_counts(df,n); masks=[]
    languages=df.language.value_counts()
    # Revised node explicitly retains und as an unknown-language stratum.
    for language,votes in sorted(languages.items()):
        if votes>=5000 and language not in ['__missing__','<err>','']:
            masks.append(('language',language,(df.language==language).to_numpy()))
    tags=[set(t) for t in df.tags]
    for tag in sorted(set().union(*tags)):
        masks.append(('category',tag,np.array([tag in x for x in tags])))
    rows=[]; contexts=[]; gv_i=df.i.to_numpy(); gv_j=df.j.to_numpy(); outcome=df.outcome.to_numpy()
    for family,name,mask in masks:
        c=all_counts(df[mask],n); edges=np.argwhere(c.sum(axis=2)>=50)
        nodes=sorted(set(edges.ravel().tolist()))
        remap={node:k for k,node in enumerate(nodes)}
        local=np.array([[remap[i],remap[j]] for i,j in edges],int).reshape(-1,2)
        if len(nodes):
            g=Graph.build([models[k] for k in nodes],local,c[edges[:,0],edges[:,1]].sum(axis=1))
            triangles=len(g.triangles)
        else: g=None; triangles=0
        supported=len(nodes)>=3 and triangles>=1
        row={'family':family,'name':name,'source_votes':int(mask.sum()),'models':len(nodes),
             'edges':len(edges),'triangles':triangles,'supported':supported,
             'selected_votes':int(c[edges[:,0],edges[:,1]].sum()) if len(edges) else 0,
             'model_names':[models[k] for k in nodes],
             'reason':'' if supported else 'needs at least three models and one triangle at >=50 votes/edge'}
        rows.append(row)
        if not supported: continue
        lookup=np.full((n,n),-1,int); lookup[edges[:,0],edges[:,1]]=np.arange(len(edges))
        code=lookup[gv_i,gv_j]; valid=code>=0
        pool_rows=np.flatnonzero(valid); group_rows=np.flatnonzero(valid&mask)
        contexts.append({'graph':g,'support':row,'group':c[edges[:,0],edges[:,1]],
                         'pool':globalc[edges[:,0],edges[:,1]],'group_rows':group_rows,
                         'pool_rows':pool_rows,'group_code':code[group_rows]*3+outcome[group_rows],
                         'pool_code':code[pool_rows]*3+outcome[pool_rows]})
    return rows,contexts

def init_worker(context,nvotes,null,matched):
    global CONTEXT
    CONTEXT=(context,nvotes,null,matched)

def bootstrap_one(seed):
    contexts,nvotes,null,matched=CONTEXT
    rng=np.random.default_rng(seed)
    multipliers=rng.multinomial(nvotes,np.full(nvotes,1/nvotes))
    gains=[]; weights=[]
    for ctx in contexts:
        e=len(ctx['graph'].edges)
        group=np.bincount(ctx['group_code'],weights=multipliers[ctx['group_rows']],minlength=3*e).reshape(e,3).astype(int)
        pool=np.bincount(ctx['pool_code'],weights=multipliers[ctx['pool_rows']],minlength=3*e).reshape(e,3).astype(int)
        value=contrast(ctx['graph'],group,pool,rng,null=null,matched=matched)
        gains.append(value['heterogeneity_gain']); weights.append(int(group.sum()))
    return {'gain':float(np.average(gains,weights=weights)),'group_gains':gains,'weights':weights}

def run_tests(out):
    from . import test_core,test_graph
    suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromModule(m) for m in [test_core,test_graph]])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful(): raise RuntimeError('R2 graph regression tests failed')
    # Analytic zero control uses true BT logits; smoothing sampled counts is tested separately.
    edges=np.array([[0,1],[0,2],[1,2],[2,3]])
    g=Graph.build(list('abcd'),edges,[50,80,120,100]); r=np.array([-1.,0.,.5,1.])
    zero=float(g.decompose(r[edges[:,0]]-r[edges[:,1]]))
    write_json(out/'results/10/graph_control.json',{'control_bt_kappa':zero,'tests_run':result.testsRun})
    return {'control_bt_kappa':zero,'tests_run':result.testsRun,'heterogeneity_gain':0.}

def mixtures(out,g,c,args):
    path='results/10/graph_mixtures.json'; prefix=os.environ.get('LOOP_GCS_DIR','')
    signature=hash_json({'counts':c,'models':g.models,'seed':args.seed,'restarts':args.restarts})
    if restore(out,path,prefix):
        cached=json.loads((out/path).read_text())
        if cached.get('signature')==signature: return cached['rows']
    rng=np.random.default_rng(args.seed); train=rng.binomial(c,.8); test=c-train
    w,n=g.matrices(c); tw,tn=g.matrices(train); vw,vn=g.matrices(test)
    rows=[]
    for k in [1,2,3]:
        if k==1: full=fit_bt(w,n); held=fit_bt(tw,tn)
        else:
            full=fit_mixture(w,n,k,seed=args.seed,restarts=args.restarts,workers=args.workers)
            held=fit_mixture(tw,tn,k,seed=args.seed,restarts=args.restarts,workers=args.workers)
        i,j=g.edges.T; predicted=np.clip(full['p'][i,j],1e-12,1-1e-12)
        observed=g.logits(c); residual=observed-logit(predicted)
        energy=float(np.sum(g.weights*observed**2)); cyclic=float(g.decompose(observed))*energy
        remaining=float(g.decompose(residual))*float(np.sum(g.weights*residual**2))
        rows.append({'components':k,'train_loss':full['loss'],
                     'heldout_loss':cross_entropy(held['p'],vw,vn),'fit_converged':full.get('converged',True),
                     'heldout_fit_converged':held.get('converged',True),
                     'fraction_cyclic_energy_explained':1-remaining/cyclic if cyclic>1e-24 else None,
                     'fit':full})
        progress(out,.83+.04*k,{'mixture_components':k})
    write_json(out/path,{'signature':signature,'rows':rows,'models':g.models,'edges':g.edges,
                        'counts':c,'scope':'all pooled edges with >=50 votes; no complete-graph restriction'}); publish(out)
    return rows

def real(out,args):
    df,models,provenance=load_data(out,args)
    support,contexts=prepare_groups(df,models)
    write_json(out/'results/10/graph_support.json',support)
    pd.DataFrame([{k:v for k,v in row.items() if k!='model_names'} for row in support]).to_csv(out/'results/10/graph_support.csv',index=False)
    g,c,artifact=main_matrix(df,models); write_json(out/'results/10/merged_main_matrix.json',artifact)
    _,_,base=main_matrix(df[df.release=='140k'],models)
    write_json(out/'results/10/base140k_main_matrix.json',base)
    family_counts={f:sum(r['supported'] and r['family']==f for r in support) for f in ['language','category']}
    progress(out,.15,{'usable_votes':len(df),'supported_languages':family_counts['language'],
                      'supported_categories':family_counts['category']})
    publish(out)
    if min(family_counts.values())<2:
        raise RuntimeError(f'Revised graph design needs >=2 supported groups in both partitions: {family_counts}')
    state={'source':provenance,'supported_groups':family_counts,'base140k_hash_r1_format':base['hash_r1_format'],
           'merged_hash_r1_format':artifact['hash_r1_format'],
           'graph_rule':'all observed edges with >=50 group votes; fixed group-frequency Hodge weights, no imputation'}
    if args.mode=='support':
        return {'supported_languages':family_counts['language'],'supported_categories':family_counts['category'],
                'usable_votes':len(df),'support_qualification':1},state
    signature=hash_json({'data':provenance['data_hash'],'groups':support,'seed':args.seed,
                        'null':args.null,'matched':args.matched,'method':'weighted-graph-v1'})
    prefix=os.environ.get('LOOP_GCS_DIR','')
    pointpath='results/10/graph_points.json'; points=[]
    if restore(out,pointpath,prefix):
        saved=json.loads((out/pointpath).read_text())
        if saved.get('signature')==signature: points=saved['rows']
    for index,ctx in enumerate(contexts):
        if index<len(points): continue
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,index,999]))
        row=contrast(ctx['graph'],ctx['group'],ctx['pool'],rng,null=max(1000,args.null),matched=max(128,args.matched),full=True)
        row.update({'family':ctx['support']['family'],'name':ctx['support']['name'],
                    'models':ctx['graph'].models,'edges':ctx['graph'].edges,'hodge_weights':ctx['graph'].weights})
        points.append(row); write_json(out/pointpath,{'signature':signature,'rows':points}); publish(out)
        progress(out,.15+.15*(index+1)/len(contexts),{'point_groups_done':index+1})
    point_weights=np.array([r['group']['votes'] for r in points],float)
    gain=float(np.average([r['heterogeneity_gain'] for r in points],weights=point_weights))
    bootpath='results/10/graph_bootstrap.json'; samples=[]
    if restore(out,bootpath,prefix):
        saved=json.loads((out/bootpath).read_text())
        if saved.get('signature')==signature: samples=saved['samples']
    seeds=[int(s.generate_state(1)[0]) for s in np.random.SeedSequence([args.seed,12345]).spawn(args.bootstrap)]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,
                             initargs=(contexts,len(df),args.null,args.matched)) as executor:
        for batch in range(len(samples),args.bootstrap,64):
            samples.extend(executor.map(bootstrap_one,seeds[batch:min(batch+64,args.bootstrap)]))
            write_json(out/bootpath,{'signature':signature,'samples':samples}); publish(out)
            progress(out,.30+.50*len(samples)/args.bootstrap,{'bootstrap_done':len(samples)})
    draws=np.array([s['gain'] for s in samples]); centered=draws-draws.mean()
    lo,hi=gain+np.quantile(centered,[.025,.975])
    # Explicit weak symmetric prior, normal bootstrap likelihood approximation.
    se=float(draws.std(ddof=1)); prior_sd=.25
    postvar=1/(1/prior_sd**2+1/max(se**2,1e-20)); postmean=postvar*gain/max(se**2,1e-20)
    probability=float(ndtr(postmean/np.sqrt(postvar)))
    rows=[]
    for index,row in enumerate(points):
        series=np.array([s['group_gains'][index] for s in samples]); spread=series-series.mean()
        a,b=row['heterogeneity_gain']+np.quantile(spread,[.025,.975])
        rows.append({'family':row['family'],'name':row['name'],'votes':row['group']['votes'],
                     'heterogeneity_gain':row['heterogeneity_gain'],'ci_low':a,'ci_high':b,
                     **{'group_'+k:v for k,v in row['group'].items() if isinstance(v,(int,float))},
                     **{'pooled_'+k:v for k,v in row['pooled_matched'].items() if isinstance(v,(int,float))}})
    pd.DataFrame(rows).to_csv(out/'results/10/graph_results.csv',index=False)
    mix_graph,mix_counts=pooled_graph(df,models)
    mix=mixtures(out,mix_graph,mix_counts,args)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,max(4,.25*len(rows))))
    for index,row in enumerate(rows):
        ax.plot([row['ci_low'],row['ci_high']],[index,index],color='#0072B2')
        ax.plot(row['heterogeneity_gain'],index,'o',color='#0072B2')
    ax.set_yticks(range(len(rows)),[r['name'].removeprefix('tag:') for r in rows],fontsize=7)
    ax.axvline(0,color='black',lw=.8); ax.set_xlabel('Matched pooled excess cyclic share − group excess cyclic share')
    fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(out/f'keep/figures/r2_graph_heterogeneity.{ext}',dpi=200)
    plt.close(fig)
    metrics={'heterogeneity_gain':gain,'heterogeneity_gain_ci_low':float(lo),'heterogeneity_gain_ci_high':float(hi),
             'posterior_positive_normal_approx':probability,'bootstrap_standard_error':se,
             'supported_languages':family_counts['language'],'supported_categories':family_counts['category'],
             'cyclic_share_kappa':float(np.average([r['group']['kappa'] for r in points],weights=point_weights)),
             'mixture2_heldout_gain':mix[0]['heldout_loss']-mix[1]['heldout_loss'],
             'mixture3_heldout_gain':mix[0]['heldout_loss']-mix[2]['heldout_loss']}
    for family in ['language','category']:
        which=[i for i,r in enumerate(points) if r['family']==family]
        metrics[family+'_heterogeneity_gain']=float(np.average([points[i]['heterogeneity_gain'] for i in which],weights=point_weights[which]))
    state.update({'bootstrap':'joint multinomial over votes; fixed graph and Hodge weights; null refit and pool rematched each draw',
                  'interval':'bootstrap spread recentered at observed gain to avoid reporting the bootstrap noise bias as a new effect',
                  'posterior_assumption':'Normal(0,0.25^2) prior; Normal(observed gain, bootstrap variance) likelihood approximation; not an exact posterior',
                  'group_weighting':'selected group votes; overlapping category memberships each count and their covariance is retained by the joint bootstrap',
                  'unsupported_groups':[r for r in support if not r['supported']]})
    section=f'''# Block 10: graph-based heterogeneous preferences\n\nMeasured: vote-weighted heterogeneity gain {gain:.6g}; joint-bootstrap interval [{lo:.6g}, {hi:.6g}]. Supported groups: {family_counts}. Both language and category coverage criteria are met.\n\nThe weak symmetric Normal prior and bootstrap-normal likelihood approximation give probability {probability:.3f} of a positive gain; this confidence is conditional on that approximation. The prior probability was 0.5.\n\nEach group uses its observed >=50-vote edges, weighted by group edge counts. Pooled votes are subsampled without replacement to exactly those per-edge counts. Logits use the R1 continuity correction. Missing edges are not filled. Triangle and harmonic shares, BT fit quality, BT-null corrections, and all unsupported groups are saved. The effect is descriptive and does not establish causal voter types.\n\nTables: graph_support.csv and graph_results.csv; source and deduplication audit: merged_source.json; raw draws: graph_bootstrap.json; mixture fits: graph_mixtures.json; figure: r2_graph_heterogeneity.png/pdf. The 2/3-component held-out likelihood gains are {metrics['mixture2_heldout_gain']:.6g} and {metrics['mixture3_heldout_gain']:.6g}; inspect fit convergence and residual cyclic energy before attributing explanatory power.\n'''
    (out/'results/10/section.md').write_text(section)
    return metrics,state

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--mode',choices=['support','real','control'],required=True)
    parser.add_argument('--workers',type=int,default=32); parser.add_argument('--bootstrap',type=int,default=1000)
    parser.add_argument('--null',type=int,default=128); parser.add_argument('--matched',type=int,default=16)
    parser.add_argument('--restarts',type=int,default=8); parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--cache-prefix',default=''); args=parser.parse_args()
    out=Path(os.environ['LOOP_RUN_DIR']); (out/'results/10').mkdir(parents=True,exist_ok=True)
    (out/'keep/figures').mkdir(parents=True,exist_ok=True); started=time.monotonic()
    progress(out,0,{'mode':args.mode}); control=run_tests(out)
    if args.mode=='control': metrics,state=control,{'control_expected_bt_kappa':0.}
    else: metrics,state=real(out,args)
    manifest=publish(out)
    state.update({'artifacts':manifest,'exploitability_E0':None,'regularized_gap_Etau':None,
                  'max_real_eigenvalue':None,'oscillation_amplitude':None,
                  'cyclic_share_kappa':metrics.get('cyclic_share_kappa'),
                  'not_applicable':'R2 does not simulate policy dynamics'})
    write_json(out/'result.json',{'metrics':metrics,'state':state,'cost':0.,'tracking_url':'',
                                 'wall_seconds':time.monotonic()-started})
    progress(out,1,metrics)

if __name__=='__main__': main()
