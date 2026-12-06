"""Secondary: judge-P compression scored against held-out MT-Bench human votes.
This is conditional on fixed judge predictions, not a fit to test human outcomes.
"""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
from sim.n21 import experiment as E
from sim.n21.model import fit,scores

def get_source(src):
    import fsspec
    root=src['store'].rstrip('/')
    for suffix in ['/keep/run/matrices.jsonl','/matrices.jsonl']:
        try:
            with fsspec.open(root+suffix,'rb') as f:raw=f.read()
            records={r['id']:r for r in map(json.loads,raw.decode().splitlines())}
            return {k:records[k] for k in src['item_ids']},dict(run=src['run'],uri=root+suffix,sha256=__import__('hashlib').sha256(raw).hexdigest())
        except FileNotFoundError:
            if suffix=='/matrices.jsonl':raise
    raise RuntimeError('No source')

def projection(record):
    P=np.asarray(record['matrices']['logit_average']);n=len(P);i,j=np.triu_indices(n,1)
    if not np.allclose(P+P.T,1,atol=1e-7):raise ValueError('Nonreciprocal judge P')
    p=np.clip(P[i,j],1e-8,1-1e-8);c=np.column_stack([p,1-p,np.zeros(len(p))]);out={}
    for d in [0,2,4,8]:
        f=fit(n,d,i,j,c,1e-8)
        if not f['success']:raise ValueError(f'Judge projection did not converge d={d}: {f["gradient"]}')
        s=scores(f['x'],n,d,i,j);S=np.zeros((n,n));S[i,j]=s;S[j,i]=-s;out[str(d)]=S
    return dict(id=record['id'],models=record['models'],scores=out,
                probability_clips=int(np.sum(p!=P[i,j])))

def lp(s,nu):
    x=np.column_stack([s/2,-s/2,np.full(len(s),nu)])
    return x-logsumexp(x,axis=1,keepdims=True)

def run(a):
    groups=json.loads(Path('sim/n21/judge-sources.json').read_text());group=groups[a.group]
    if group['dataset']!='mt':raise ValueError('Human votes available only for MT-Bench')
    E.progress(0.,judge=group['judge'],mode=group['mode'])
    with ThreadPoolExecutor(12) as pool:parts=list(pool.map(get_source,group['sources']))
    records={};receipts=[]
    for rs,receipt in parts:
        rs={k:v for k,v in rs.items() if k in set(group['expected_ids'])}
        if set(rs)&set(records):raise ValueError('Duplicate ownership')
        records.update(rs);receipts.append(receipt)
    # Reuse the already measured CPU-fp32 preflight item omitted from n22's registry.
    supplement=json.loads(Path('sim/n21/judge-archive-supplement.json').read_text())
    from scipy.special import expit
    for r in supplement['records']:
        if r['judge']!=group['judge'] or group['mode']!='off' or r['id'] in records:continue
        if r['pool']!='cpu' or r['dtype']!='float32':raise ValueError('Archive precision mismatch')
        n=len(r['models']);P=np.full((n,n),.5)
        for (i,j),first,reverse in zip(r['ij'],r['d_first'],r['d_reverse']):
            P[i,j]=expit((first-reverse)/2);P[j,i]=1-P[i,j]
        records[r['id']]=dict(id=r['id'],models=r['models'],matrices={'logit_average':P})
        receipts.append(dict(run=r['run'],archive_commit=supplement['source_commit'],id=r['id']))
    missing=sorted(set(group['expected_ids'])-set(records))
    if missing and not (group['group']==5 and missing==['mt-81-1']):raise RuntimeError(f'Unexpected missing judge items: {missing}')
    with ProcessPoolExecutor(8) as pool:proj=list(pool.map(projection,records.values()))
    projected={r['id']:r for r in proj}
    # The public revision is the same pinned source used to freeze the human folds.
    from huggingface_hub import hf_hub_download
    manifest=json.loads(Path('sim/n21/frozen/mtbench.json').read_text());src=manifest['source']
    human=pd.concat([pd.read_parquet(hf_hub_download(src['repo'],f,repo_type='dataset',revision=src['revision'],token=False)) for f in src['files']])
    observations=[];missing_human_votes=0
    for r in human.itertuples():
        key=f'mt-{int(r.question_id)}-{int(r.turn)}'
        # Panel IDs use a fixed numeric question field; reject unknown mappings.
        if key not in projected:
            key=f'mt-{int(r.question_id):03d}-{int(r.turn)}'
        if key not in projected:
            if f'mt-{int(r.question_id)}-{int(r.turn)}' in missing:
                missing_human_votes+=1;continue
            raise ValueError(f'Human question absent from panel: {key}')
        q=projected[key];i=q['models'].index(r.model_a);j=q['models'].index(r.model_b)
        y=0 if r.winner=='model_a' else 1 if r.winner=='model_b' else 2 if str(r.winner).startswith('tie') or r.winner=='both_bad' else -1
        if y<0:raise ValueError('Unknown human label')
        observations.append(dict(prompt=str(r.question_id),rater=str(r.judge),outcome=y,
            **{f's{d}':float(q['scores'][str(d)][i,j]) for d in [0,2,4,8]}))
    df=pd.DataFrame(observations);df['fold']=df.prompt.map(lambda p:E.codegroup(p,'outer',5))
    rows=[];selection=[]
    for fold in range(5):
        te=df.fold==fold;tr=(~te)&~df.rater.isin(set(df.loc[te,'rater']))
        if not tr.any() or not te.any():raise ValueError(f'No strict calibration train/test fold {fold}')
        y=df.outcome.to_numpy()
        frame=pd.DataFrame(dict(prompt=df.loc[te,'prompt'],votes=1.,fold=fold))
        for d in [0,2,4,8]:
            s=df[f's{d}'].to_numpy()
            def loss(nu):
                L=lp(s[tr],nu);return -float(L[np.arange(tr.sum()),y[tr]].sum())
            opt=minimize_scalar(loss,bounds=(-30,20),method='bounded')
            if not opt.success:raise ValueError('Tie calibration failed')
            L=lp(s[te],opt.x);frame[f'd{d}']=L[np.arange(te.sum()),y[te]]
            frame[f'd{d}_correct']=(L.argmax(1)==y[te]).astype(int)
            selection.append(dict(fold=fold,d=d,log_nu=float(opt.x),train_votes=int(tr.sum())))
        rows.append(frame)
    by=pd.concat(rows).groupby(['prompt','fold']).sum().reset_index()
    rng=np.random.default_rng(0);ix=rng.integers(0,len(by),(2000,len(by)));summaries=[]
    for d in [2,4,8]:
        gain=(by[f'd{d}']-by.d0).to_numpy();v=by.votes.to_numpy();boot=gain[ix].sum(1)/v[ix].sum(1)
        lo,hi=np.quantile(boot,[.025,.975]);summaries.append(dict(d=d,gain_per_vote=float(gain.sum()/v.sum()),ci_low=float(lo),ci_high=float(hi),
          fold_signs=[int(np.sign((b[f'd{d}']-b.d0).sum())) for _,b in by.groupby('fold')]))
    E.write(E.outdir()/'judge-human-summary.json',dict(group={k:v for k,v in group.items() if k!='sources'},
        estimand='Fixed judge P compressed to BT or skew models, scored on human votes; tie calibrated on strict outer training only',
        summaries=summaries,tie_calibration=selection,sources=receipts,missing_ids=missing,missing_human_votes=missing_human_votes,complete_panel=not missing,probability_clips=sum(q['probability_clips'] for q in proj)))
    by.to_csv(E.outdir()/'judge-human-groups.csv',index=False)
    E.result(dict(judge=group['judge'],mode=group['mode'],human_votes=len(df),
        judge_gpm8_vs_bt_gain_per_vote=summaries[-1]['gain_per_vote'],label_agreement=float(by.d8_correct.sum()/by.votes.sum())))
    E.progress(1.,human_votes=len(df))
