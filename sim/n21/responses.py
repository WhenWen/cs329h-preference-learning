"""Secondary fixed-response, new-rater comparison; no shared response encoder."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sim.n21 import experiment as E
from sim.n21 import r7_sources as D
from sim.n21.data import votes
from sim.n21.analysis import aggregate,masks,candidate,select
from sim.n21.model import fit,logprob,REGS

def prepare(a):
    if a.dataset=='summarize':
        raw=D.summarize_comparisons().reset_index(drop=True)
        df=votes(pd.DataFrame(dict(a=raw.ta,b=raw.tb,y=raw.y,prompt=raw.post.astype(str),rater=raw.worker.astype(str))))
    elif a.dataset=='prism':
        # Each interaction's votes come from its single conversational user.
        raw=D.prism_votes().reset_index(drop=True)
        df=votes(pd.DataFrame(dict(a=raw.a,b=raw.b,y=raw.y,prompt=raw.conversation.astype(str)+'|'+raw.turn.astype(str),rater=raw.user.astype(str))))
    else:raise ValueError('Source does not carry stable rater identities')
    df=df[df.a!=df.b].copy()
    for level,k in [('outer',5),('inner',3)]:df[level+'_rater']=df.rater.map(lambda g:E.codegroup(g,level,k))
    eligible=[];several=0
    for prompt,g in df.groupby('prompt',sort=True):
        if g.rater.nunique()<2 or len(set(g.a)|set(g.b))<3:continue
        several+=1
        for fold in range(5):
            try:
                tr,te=masks(g,'rater',fold)
                train=g[tr];test=g[te]
                if not (set(test.a)|set(test.b)) <= (set(train.a)|set(train.b)):continue
                for inner in range(3):
                    it,iv=masks(train,'rater',inner,column='inner')
                    if not (set(train[iv].a)|set(train[iv].b)) <= (set(train[it].a)|set(train[it].b)):
                        raise ValueError('Unseen response in inner validation')
                eligible.append(dict(prompt=prompt,fold=fold,train_votes=int(tr.sum()),test_votes=int(te.sum())))
            except ValueError:continue
    file=E.outdir()/'response-votes.parquet';df.to_parquet(file,index=False)
    pre=__import__('os').environ['LOOP_GCS_DIR'].rstrip('/')+'/keep/n21-responses'
    E.upload(file,pre+'/response-votes.parquet')
    m=dict(dataset=a.dataset,data_uri=pre+'/response-votes.parquet',data_sha256=E.digest(file),
        source=D.SOURCES[a.dataset],eligible=eligible,multi_rater_prompts=several,
        split_rule='same seed-0 outer/inner rater hashes as model-level; fixed responses reused by design',
        source_run=__import__('os').environ['LOOP_RUN_ID'],raw_votes=len(df),raw_prompts=df.prompt.nunique())
    E.write(E.outdir()/'response-manifest.json',m)
    E.result(dict(response_design_pass=1,dataset=a.dataset,multi_rater_prompts=several,eligible_prompt_folds=len(eligible)))
    E.progress(1.,eligible_prompt_folds=len(eligible))

def one(task):
    prompt,fold,g=task;items=sorted(set(g.a)|set(g.b));n=len(items)
    tr,te=masks(g,'rater',fold);train=g[tr];test=g[te];inner=[]
    for k in range(3):
        it,iv=masks(train,'rater',k,column='inner')
        inner.append((aggregate(train[it],items),aggregate(train[iv],items)))
    table=[candidate((n,d,r,inner)) for d in [0,2,4,8] for r in REGS]
    picks={'bt':select(table,[0]),'cyclic':select(table,[2,4,8])}
    ids={v:i for i,v in enumerate(items)};i=test.a.map(ids).to_numpy();j=test.b.map(ids).to_numpy();c=test[['win','loss','tie']].to_numpy()
    by=pd.DataFrame(dict(rater=test.rater.to_numpy(),votes=c.sum(1)))
    for name,pick in picks.items():
        f=fit(n,pick['d'],*aggregate(train,items),pick['reg'])
        if not f['success']:raise ValueError('Response outer refit failed')
        by[name]=(c*logprob(f['x'],n,pick['d'],i,j)).sum(1)
    return dict(prompt=prompt,fold=fold,selected=picks,groups=by.groupby('rater').sum().reset_index().to_dict('records'))

def run(a):
    E.progress(0.,dataset=a.dataset,shard=a.shard)
    from concurrent.futures import ProcessPoolExecutor
    m=json.loads(Path(f'sim/n21/frozen/{a.dataset}-responses.json').read_text())
    path=E.outdir()/'response-votes.parquet';E.download(m['data_uri'],path)
    if E.digest(path)!=m['data_sha256']:raise ValueError('Response source changed')
    df=pd.read_parquet(path)
    specs=m['eligible'][a.shard*25:(a.shard+1)*25]
    if not specs:raise ValueError('No eligible fixed-response folds')
    tasks=[(r['prompt'],r['fold'],df[df.prompt==r['prompt']]) for r in specs]
    with ProcessPoolExecutor(8) as pool:results=list(pool.map(one,tasks))
    E.write(E.outdir()/'response-folds.json',dict(dataset=a.dataset,scope='fixed responses, new raters',
         source_sha256=m['data_sha256'],eligible_total=len(m['eligible']),shard=a.shard,results=results))
    from sim.n21.analysis import shared
    E.upload(E.outdir()/'response-folds.json',shared(m)+f'/responses/{a.dataset}-{a.shard}.json')
    E.result(dict(response_prompt_folds=len(results),dataset=a.dataset));E.progress(1.,response_prompt_folds=len(results))

def read(a):
    E.progress(0.,stage='read fixed-response folds')
    registry=json.loads(Path(a.registry).read_text());allrows=[];seen=set()
    for dataset,count in registry['response_shards'].items():
        for shard in range(count):
            uri=registry.get('response_external_shards',{}).get(f'{dataset}-{shard}',registry['shared_prefix']+f'/responses/{dataset}-{shard}.json')
            p=E.outdir()/f'{dataset}-{shard}.json';E.download(uri,p);d=json.loads(p.read_text())
            for fold in d['results']:
                key=(dataset,fold['prompt'],fold['fold'])
                if key in seen:raise ValueError('Duplicate response prompt fold')
                seen.add(key)
                for g in fold['groups']:allrows.append(dict(dataset=dataset,prompt=fold['prompt'],fold=fold['fold'],**g))
    if not allrows:raise ValueError('No fixed-response scores')
    df=pd.DataFrame(allrows);df.to_csv(E.outdir()/'fixed-response-heldout-votes.csv',index=False)
    summary=[]
    for dataset,sub in df.groupby('dataset'):
        groups=sub.groupby('rater')[['votes','bt','cyclic']].sum();g=(groups.cyclic-groups.bt).to_numpy();v=groups.votes.to_numpy()
        rng=np.random.default_rng(0);ix=rng.integers(0,len(g),(2000,len(g)));boot=g[ix].sum(1)/v[ix].sum(1)
        lo,hi=np.quantile(boot,[.025,.975])
        summary.append(dict(dataset=dataset,scope='fixed responses, new raters',raters=len(groups),votes=float(v.sum()),
            eligible_prompt_folds=len(sub[['prompt','fold']].drop_duplicates()),gain_per_vote=float(g.sum()/v.sum()),
            ci_low=float(lo),ci_high=float(hi),fold_signs=[int(np.sign((f.cyclic-f.bt).sum())) for _,f in sub.groupby('fold')]))
    E.write(E.outdir()/'fixed-response-summary.json',dict(results=summary))
    E.result(dict(fixed_response_datasets=len(summary)))
    E.progress(1.,fixed_response_datasets=len(summary))
