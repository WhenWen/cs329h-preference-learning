"""CPU-only R2 analysis with independently reconstructed, pinned Arena matrices."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import expit
from .core import (kappa,fit_bt,fit_mixture,common_clique,matrix_from_counts,
                   analyze_partition,cross_entropy,stats)

SOURCE='lmarena-ai/arena-human-preference-140k'
REVISION='6322995ab34d7c2693e3f47dd13fa5caa0789a74'
WINNER_OUTCOMES={'model_a':0,'model_b':2,'tie':1,'tie (bothbad)':1,
                 'tie (both bad)':1,'both_bad':1}
RECIPE={'source':SOURCE,'revision':REVISION,'pair_minimum':50,'tie_score':.5,
        'matrix':'empirical wins plus half ties divided by battles',
        'model_set':'exact maximum clique; lexical tie break',
        'logit_clip':1e-6,'hodge':'complete graph unweighted logit squared residual energy fraction',
        'same_model_rows':'excluded','unknown_winners':'error','duplicate_id':'error'}

def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,np.generic): return x.item()
    return x

def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(obj),indent=2,allow_nan=False)+'\n')

def progress(out,fraction,metrics):
    with (out/'progress.jsonl').open('a') as f:
        f.write(json.dumps({'fraction':fraction,'metrics':clean(metrics)})+'\n')
    print(json.dumps({'fraction':fraction,'metrics':clean(metrics)}),flush=True)

def hash_json(x):
    return hashlib.sha256(json.dumps(clean(x),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def restore_partition(out,relative,signature):
    """Resume only a checkpoint with identical source, counts and numerical settings."""
    path=out/relative
    prefix=os.environ.get('LOOP_GCS_DIR','')
    if not path.exists() and prefix.startswith('gs://'):
        from google.cloud import storage
        bucket,*parts=prefix[5:].split('/')
        blob=storage.Client().bucket(bucket).blob('/'.join(parts).rstrip('/')+'/'+relative)
        if blob.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            blob.download_to_filename(str(path))
    if path.exists():
        payload=json.loads(path.read_text())
        if payload.get('signature')==signature: return payload['partition']
    return None

def flatten_tags(obj,prefix=''):
    if not isinstance(obj,dict): return {}
    tags={}
    for name,value in obj.items():
        key=prefix+'.'+name if prefix else name
        if isinstance(value,(bool,np.bool_)): tags[key]=bool(value)
        elif isinstance(value,dict): tags.update(flatten_tags(value,key))
    return tags

def eligible_languages(counts):
    """Unknown or failed language detection is not a voter-language group."""
    missing={'__missing__','und','<err>',''}
    return sorted(name for name,count in counts.items() if count>=5000 and name not in missing)

def download_votes(out):
    from huggingface_hub import HfApi,hf_hub_download
    import pyarrow.parquet as pq
    info=HfApi(token=False).dataset_info(SOURCE,revision=REVISION)
    if info.gated: raise RuntimeError('Source is gated: do not accept terms')
    files=sorted(s.rfilename for s in info.siblings if s.rfilename.endswith('.parquet'))
    if not files: raise RuntimeError('No public parquet files')
    wanted=['id','model_a','model_b','winner','language','category_tag','is_code']
    def get(name):
        path=hf_hub_download(SOURCE,name,repo_type='dataset',revision=REVISION,token=False)
        return pq.read_table(path,columns=wanted).to_pandas()
    with ThreadPoolExecutor(max_workers=7) as executor:
        frames=list(executor.map(get,files))
    df=pd.concat(frames,ignore_index=True)
    if not len(df): raise RuntimeError('No source votes')
    if df['id'].duplicated().any(): raise RuntimeError('Duplicated vote IDs')
    source_rows=len(df)
    df=df[df.model_a!=df.model_b].copy().reset_index(drop=True)
    allowed=WINNER_OUTCOMES
    unknown=set(df.winner.dropna())-set(allowed)
    if unknown or df.winner.isna().any(): raise RuntimeError(f'Unknown winner encoding: {unknown}')
    models=sorted(set(df.model_a)|set(df.model_b)); indices={m:i for i,m in enumerate(models)}
    a=df.model_a.map(indices).to_numpy(); b=df.model_b.map(indices).to_numpy()
    orientation=a<b
    df['i']=np.minimum(a,b); df['j']=np.maximum(a,b)
    outcome=df.winner.map(allowed).to_numpy()
    df['outcome']=np.where(orientation,outcome,2-outcome)
    df['language']=df.language.fillna('__missing__').astype(str)
    tags=[flatten_tags(x) for x in df.category_tag]
    for key in sorted(set().union(*(t.keys() for t in tags))):
        # Missing category values are excluded from that category comparison.
        df['tag:'+key]=[t.get(key,None) for t in tags]
    if not df.is_code.isna().all(): df['tag:is_code']=df.is_code
    provenance={'dataset':SOURCE,'revision':REVISION,'files':files,'source_rows':source_rows,
                'usable_rows':len(df),'models':models,'recipe':RECIPE,'recipe_sha256':hash_json(RECIPE)}
    write_json(out/'results/10/source.json',provenance)
    return df,models,provenance

def aggregate(df,n):
    c=np.zeros((n,n,3),dtype=np.int64)
    np.add.at(c,(df.i.to_numpy(),df.j.to_numpy(),df.outcome.to_numpy()),1)
    return c

def count_matrix(c):
    n=c.sum(axis=-1)
    return n+n.T

def subset_counts(c,models):
    i,j=np.triu_indices(len(models),1)
    s=c[np.ix_(models,models,np.arange(3))]
    return s[i,j]

def control(out,quick=False):
    import unittest
    from . import test_core
    suite=unittest.defaultTestLoader.loadTestsFromModule(test_core)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful(): raise RuntimeError('R2 tests failed')
    r=np.array([3.,0.,-3.]); ps=[expit(np.roll(r,s)[:,None]-np.roll(r,s)[None,:]) for s in range(3)]
    raw=float(kappa(np.mean(ps,axis=0)))
    bt=float(max(kappa(p) for p in ps))
    assert raw>.999999 and bt<1e-20
    baseline={}
    if not quick:
        # Preserve the existing repository's reference checks verbatim.
        for script in ['sim/check.py','sim/check2.py']:
            proc=subprocess.run([sys.executable,script],capture_output=True,text=True,check=True)
            baseline[script]=proc.stdout
    payload={'measured':{'bt_kappa':bt,'mixture_kappa':raw,'tests_run':result.testsRun},
             'derived':{'bt_kappa_expected':0.,'balanced_condorcet_mixture_kappa_expected':1.},
             'reference_checks':baseline}
    write_json(out/'results/10/control.json',payload)
    return {'heterogeneity_gain':raw-bt,'control_bt_kappa':bt,'control_mixture_kappa':raw,
            'label_agreement':1.0,'tests_run':result.testsRun},payload

def real(out,args):
    df,models,provenance=download_votes(out)
    n=len(models); allcounts=aggregate(df,n)
    main=common_clique([count_matrix(allcounts)])
    if len(main)<3: raise RuntimeError('Global pooled complete graph has fewer than three models')
    main_counts=subset_counts(allcounts,main); mainp,mainn=matrix_from_counts(main_counts,len(main))
    matrix_payload={'models':[models[i] for i in main],'P':mainp,'counts':main_counts,
                    'recipe_sha256':provenance['recipe_sha256']}
    matrix_payload['matrix_sha256']=hash_json({'models':matrix_payload['models'],'P':mainp})
    write_json(out/'results/10/pooled_matrix.json',matrix_payload)
    progress(out,.12,{'source_votes':len(df),'pooled_models':len(main)})
    partitions=[]; skipped=[]
    languages=df.language.value_counts()
    eligible=eligible_languages(languages.to_dict())
    write_json(out/'results/10/language_coverage.json',{'counts':languages.to_dict(),'eligible':eligible})
    print(json.dumps({'language_votes':languages.to_dict(),'eligible_languages':eligible}),flush=True)
    if len(eligible)>=2:
        partitions.append(('language',eligible,[aggregate(df[df.language==g],n) for g in eligible]))
    else: skipped.append({'partition':'language','reason':'fewer than two languages with 5000 votes','eligible':eligible})
    for tag in sorted(c for c in df if c.startswith('tag:')):
        a=df[df[tag]==True]; b=df[df[tag]==False]
        if len(a) and len(b): partitions.append((tag,['present','absent'],[aggregate(a,n),aggregate(b,n)]))
        else: skipped.append({'partition':tag,'reason':'no tagged or untagged votes'})
    outputs=[]; table=[]; support=[]
    for index,(name,labels,counts) in enumerate(partitions):
        # Each partition independently follows R1's maximum-clique recipe.
        # A common clique need not be a subset of the globally largest clique.
        mats=[count_matrix(c) for c in counts]
        chosen=common_clique(mats)
        if args.mode=='data-check':
            row={'partition':name,'common_models':[models[i] for i in chosen],
                 'common_model_count':len(chosen),'groups':[]}
            for label,c,mat in zip(labels,counts,mats):
                own=common_clique([mat])
                row['groups'].append({'label':label,'votes':int(c.sum()),
                    'edges_ge_50':int(np.triu(mat>=50,1).sum()),
                    'own_clique_models':[models[i] for i in own],'own_clique_size':len(own)})
            support.append(row)
            print(json.dumps({'support':row}),flush=True)
        if len(chosen)<3:
            skipped.append({'partition':name,'reason':'common >=50-vote graph has fewer than three models',
                            'largest_common_models':len(chosen)})
            continue
        groups=[subset_counts(c,chosen) for c in counts]
        if args.mode=='data-check':
            outputs.append({'partition':name,'models':[models[i] for i in chosen],
                            'votes':[int(c.sum()) for c in groups]})
            continue
        signature=hash_json({'recipe':RECIPE,'counts':groups,'models':chosen,
                             'seed':args.seed+index,'boot':args.bootstrap,'null':args.null})
        checkpoint=f'results/10/checkpoints/partition-{index}.json'
        res=restore_partition(out,checkpoint,signature)
        if res is None:
            res=analyze_partition(groups,len(chosen),seed=args.seed+index,boot=args.bootstrap,
                                  null=args.null,workers=args.workers)
        res.update({'partition':name,'labels':labels,'models':[models[i] for i in chosen],
                    'model_count':len(chosen),'eligible_votes_before_model_restriction':[int(c.sum()) for c in counts],
                    'counts':groups,'seed':args.seed+index})
        outputs.append(res)
        write_json(out/checkpoint,{'signature':signature,'partition':res})
        publish(out)
        for label,row,weight in zip(labels,res['groups'],res['weights']):
            table.append({'partition':name,'group':label,'model_count':len(chosen),'weight':weight,
                          **{k:v for k,v in row.items() if k not in ['p','bt_p']}})
        table.append({'partition':name,'group':'pooled','model_count':len(chosen),'weight':1.,
                      **{k:v for k,v in res['pooled'].items() if k not in ['p','bt_p']}})
        progress(out,.15+.65*(index+1)/max(1,len(partitions)),
                 {'partitions_done':len(outputs),'last_heterogeneity_gain':res['heterogeneity_gain']})
    write_json(out/'results/10/skipped.json',skipped)
    if args.mode=='data-check':
        write_json(out/'results/10/support_audit.json',support)
        write_json(out/'results/10/data_coverage.json',outputs)
    print(json.dumps({'skipped_comparisons':skipped}),flush=True)
    publish(out)
    if not outputs: raise RuntimeError('No eligible language/category comparisons; no scientific result')
    # Do not quietly call a category-only result the full R2 experiment.
    if not any(x['partition']=='language' for x in outputs):
        raise RuntimeError('Language comparison lacks support; request larger-data follow-up')
    if not any(x['partition'].startswith('tag:') for x in outputs):
        raise RuntimeError('Category comparison lacks support')
    if args.mode=='data-check':
        write_json(out/'results/10/data_coverage.json',outputs)
        return {'data_qualification':1,'supported_partitions':len(outputs),
                'pooled_models':len(main)}, {'coverage':outputs,'source':provenance,
                                           'matrix_sha256':matrix_payload['matrix_sha256']}
    m=len(outputs)
    for row in outputs:
        row['simultaneous_ci_low'],row['simultaneous_ci_high']=np.quantile(
            row['bootstrap_gain'],[.025/m,1-.025/m])
    # Median of simultaneous bounds is conservative under dependence between tags.
    gain=float(np.median([x['heterogeneity_gain'] for x in outputs]))
    lo=float(np.median([x['simultaneous_ci_low'] for x in outputs]))
    hi=float(np.median([x['simultaneous_ci_high'] for x in outputs]))
    write_json(out/'results/10/partitions.json',outputs)
    pd.DataFrame(table).to_csv(out/'results/10/group_statistics.csv',index=False)
    pd.DataFrame([{k:v for k,v in x.items() if k in ['partition','model_count','heterogeneity_gain',
        'gain_ci_low','gain_ci_high','simultaneous_ci_low','simultaneous_ci_high','bootstrap_positive_fraction']}
        for x in outputs]).to_csv(out/'results/10/heterogeneity.csv',index=False)
    progress(out,.82,{'heterogeneity_gain':gain,'gain_ci_low':lo,'gain_ci_high':hi})
    rng=np.random.default_rng(args.seed)
    train=rng.binomial(main_counts,.8); test=main_counts-train
    trainp,trainn=matrix_from_counts(train,len(main)); testp,testn=matrix_from_counts(test,len(main))
    mixrows=[]
    for k in [1,2,3]:
        if k==1:
            fit=fit_bt(mainp*mainn,mainn); held=fit_bt(trainp*trainn,trainn)
        else:
            fit=fit_mixture(mainp*mainn,mainn,k,seed=args.seed,restarts=args.restarts,workers=args.workers)
            held=fit_mixture(trainp*trainn,trainn,k,seed=args.seed,restarts=args.restarts,workers=args.workers)
        predicted=fit['p']
        # Residual cyclic energy relative to the empirical logit matrix.
        from scipy.special import logit
        y=logit(np.clip(mainp,1e-6,1-1e-6)); z=logit(np.clip(predicted,1e-6,1-1e-6))
        residual=y-z; s=residual.mean(axis=1)
        curl=residual-s[:,None]+s[None,:]
        cyclic_energy=float(kappa(mainp)*(y*y).sum())
        mixrows.append({'components':k,'fit':fit,
            'heldout_log_loss':cross_entropy(held['p'],testp*testn,testn),
            'heldout_fit_converged':held.get('converged',True),
            'cyclic_share_fitted':float(kappa(predicted)),
            'cyclic_residual_over_observed_energy':float((curl*curl).sum()/(y*y).sum()),
            'fraction_cyclic_energy_explained':float(1-(curl*curl).sum()/cyclic_energy) if cyclic_energy>1e-24 else None,
            'saturated_log_loss':cross_entropy(mainp,mainp*mainn,mainn)})
        progress(out,.82+.04*k,{'mixture_components_done':k})
    write_json(out/'results/10/mixtures.json',mixrows)
    pd.DataFrame([{k:v for k,v in row.items() if k!='fit'}|
                  {'training_log_loss':row['fit']['loss'],'fit_converged':row['fit'].get('converged',True)}
                  for row in mixrows]).to_csv(out/'results/10/mixtures.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,max(3,.35*m)))
    for i,row in enumerate(outputs):
        ax.plot([row['gain_ci_low'],row['gain_ci_high']],[i,i],color='#0072B2')
        ax.plot(row['heterogeneity_gain'],i,'o',color='#0072B2')
    ax.axvline(0,color='black',lw=.8); ax.set_yticks(range(m),[x['partition'].removeprefix('tag:') for x in outputs])
    ax.set_xlabel('Pooled excess cyclic share − weighted within-group excess share')
    ax.set_title('Arena heterogeneity: vote-bootstrap 95% intervals'); fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(out/f'keep/figures/r2_heterogeneity.{ext}',dpi=200)
    plt.close(fig)
    metrics={'heterogeneity_gain':gain,'heterogeneity_gain_ci_low':lo,'heterogeneity_gain_ci_high':hi,
             'language_heterogeneity_gain':next(x['heterogeneity_gain'] for x in outputs if x['partition']=='language'),
             'eligible_partitions':m,'cyclic_share_kappa':float(kappa(mainp)),
             'mixture2_heldout_gain':mixrows[0]['heldout_log_loss']-mixrows[1]['heldout_log_loss'],
             'mixture3_heldout_gain':mixrows[0]['heldout_log_loss']-mixrows[2]['heldout_log_loss'],
             'mixture2_fraction_cyclic_energy_explained':mixrows[1]['fraction_cyclic_energy_explained'],
             'mixture3_fraction_cyclic_energy_explained':mixrows[2]['fraction_cyclic_energy_explained']}
    interpretation='positive' if lo>0 else ('negative' if hi<0 else 'not resolved')
    section=f'''# Block 10: heterogeneous Arena preferences\n\nMeasured: median heterogeneity gain {gain:.6g}; conservative simultaneous-bootstrap interval [{lo:.6g}, {hi:.6g}] ({interpretation}). Positive gain means pooling increases the cyclic share after subtracting a BT sampling-noise baseline.\n\nSource: {SOURCE}, revision {REVISION}. Matrix hash: {matrix_payload['matrix_sha256']}. Tables: group_statistics.csv, heterogeneity.csv, mixtures.csv. Figure: r2_heterogeneity.png/pdf. Raw partitions and bootstrap replicates: partitions.json.\n\nDerived: the null preserves fitted BT pair means and tie frequencies where feasible. Each partition uses a common complete graph with at least 50 votes per edge per group; different partitions can use different graphs. Category tests are tag versus complement, with missing tags excluded. Primary readout is the median across eligible partitions; its bounds use Bonferroni simultaneous intervals to allow dependence between tags.\n\nPrior for positive heterogeneity gain: 50%. Bootstrap positive fractions are resampling summaries, not posterior probabilities. Use the magnitude, intervals, support, and control qualification to update this prior; no significance-test decision is imposed. Mixture held-out gains and residual cycles are descriptive evidence about representational fit, not evidence of identifiable voter types.\n\nDynamics-only state variables and trajectory label agreement are not applicable to R2. A separate analytic control must qualify these results. Coverage omissions are listed in skipped.json.\n'''
    (out/'results/10/section.md').write_text(section)
    return metrics,{'source':provenance,'matrix_sha256':matrix_payload['matrix_sha256'],
                    'skipped':skipped,'primary_aggregation':'median eligible partition gains',
                    'interval':'median of Bonferroni simultaneous bootstrap bounds',
                    'hypothesis_prior_positive':.5}

def publish(out):
    prefix=os.environ.get('LOOP_GCS_DIR','')
    files=[p for root in ['results','keep'] for p in (out/root).rglob('*') if p.is_file()]
    manifest=[]
    if prefix.startswith('gs://'):
        from google.cloud import storage
        bucket,*parts=prefix[5:].split('/'); base='/'.join(parts).rstrip('/')
        client=storage.Client(); b=client.bucket(bucket)
        for p in files:
            rel=p.relative_to(out).as_posix(); name=f'{base}/{rel}'
            b.blob(name).upload_from_filename(str(p)); manifest.append('gs://'+bucket+'/'+name)
    elif prefix:
        raise RuntimeError(f'Unsupported store for CPU arm: {prefix}')
    return manifest

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--mode',choices=['control','quick','real','data-check'],required=True)
    parser.add_argument('--bootstrap',type=int,default=2000); parser.add_argument('--null',type=int,default=128)
    parser.add_argument('--workers',type=int,default=32); parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--restarts',type=int,default=8)
    parser.add_argument('--verify',action='store_true',help='run regression tests before the selected mode')
    args=parser.parse_args()
    start=time.monotonic(); out=Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True,exist_ok=True)
    (out/'results/10').mkdir(parents=True,exist_ok=True); (out/'keep/figures').mkdir(parents=True,exist_ok=True)
    progress(out,0,{'mode':args.mode})
    if args.verify: control(out,quick=True)
    metrics,detail=real(out,args) if args.mode in ['real','data-check'] else control(out,args.mode=='quick')
    state={'exploitability_E0':None,'regularized_gap_Etau':None,'max_real_eigenvalue':None,
           'oscillation_amplitude':None,'cyclic_share_kappa':metrics.get('cyclic_share_kappa',metrics.get('control_mixture_kappa')),
           'not_applicable':'R2 fits preference matrices, not policy trajectories',**detail}
    manifest=publish(out); state['artifacts']=manifest
    result={'metrics':metrics,'state':state,'cost':0.0,'tracking_url':'',
            'cpu_hours':args.workers*(time.monotonic()-start)/3600,
            'wall_seconds':time.monotonic()-start,'run_id':os.environ.get('LOOP_RUN_ID')}
    write_json(out/'result.json',result)
    progress(out,1,metrics)

if __name__=='__main__': main()
