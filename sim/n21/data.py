"""Public sources -> grouped model-level vote counts; never infer rater identities."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download, HfFileSystem

DATASETS=['arena','mtbench','rapidata-style','rapidata-coherence','rapidata-alignment',
          'summarize','axis','multipref','prism','r6']

def h(x):
    return hashlib.sha256(str(x).encode()).hexdigest()

def parquet(repo, wanted, optional=()):
    info=HfApi(token=False).dataset_info(repo)
    if info.gated: raise RuntimeError(f'Gated dataset: {repo}')
    fs=HfFileSystem(token=False)
    files=sorted(fs.glob(f'datasets/{repo}@{info.sha}/data/*.parquet'))
    if not files: raise RuntimeError(f'No parquet: {repo}')
    def read(f):
        import pyarrow.parquet as pq
        with fs.open(f,'rb',block_size=262144,cache_type='bytes') as fh:
            pf=pq.ParquetFile(fh)
            cols=wanted+[c for c in optional if c in pf.schema_arrow.names]
            return pf.read(columns=cols).to_pandas()
    with ThreadPoolExecutor(12) as ex: parts=list(ex.map(read,files))
    return pd.concat(parts,ignore_index=True),dict(repo=repo,revision=info.sha,files=files)

def votes(df):
    if not df.y.isin([0.,.5,1.]).all(): raise ValueError('Unknown vote outcome')
    df['win']=(df.y==1.).astype(float); df['loss']=(df.y==0.).astype(float)
    df['tie']=(df.y==.5).astype(float)
    return df.drop(columns='y')

def load(name):
    meta={}
    if name=='arena':
        d,meta=parquet('lmarena-ai/arena-human-preference-140k',['model_a','model_b','winner'],
                       ['id','question_id','conversation_id','battle_id','evaluation_session_id'])
        w=d.winner.astype(str)
        if not w.isin(['model_a','model_b','tie','tie (bothbad)','both_bad']).all():
            raise ValueError(f'Unknown Arena outcome: {w.unique()}')
        # Coalesce any shared battle or conversation identifier by union-find.
        parent=list(range(len(d)))
        def root(i):
            while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
            return i
        ids=[c for c in ['id','question_id','conversation_id','battle_id','evaluation_session_id'] if c in d]
        if not ids: raise ValueError('Arena has no stable battle/conversation ID')
        for c in ids:
            seen={}
            for k,v in enumerate(d[c]):
                if pd.isna(v): continue
                v=str(v)
                if v in seen: parent[root(k)]=root(seen[v])
                else: seen[v]=k
        df=pd.DataFrame(dict(a=d.model_a,b=d.model_b,y=np.where(w=='model_a',1.,np.where(w=='model_b',0.,.5)),
                             prompt=[f'battle:{root(k)}' for k in range(len(d))],rater=''))
        meta['group_identifiers']=ids
        df=votes(df)
    elif name=='mtbench':
        repo='lmsys/mt_bench_human_judgments'; info=HfApi(token=False).dataset_info(repo)
        if info.gated: raise RuntimeError('MT-Bench gated')
        files=[s.rfilename for s in info.siblings if s.rfilename.startswith('data/human-')]
        if not files: raise ValueError('Missing human split')
        d=pd.concat([pd.read_parquet(hf_hub_download(repo,f,repo_type='dataset',revision=info.sha,token=False)) for f in files])
        w=d.winner.astype(str)
        if not w.isin(['model_a','model_b','tie','tie (bothbad)','both_bad']).all(): raise ValueError('MT outcome')
        df=votes(pd.DataFrame(dict(a=d.model_a,b=d.model_b,y=np.where(w=='model_a',1.,np.where(w=='model_b',0.,.5)),
                        prompt=d.question_id.astype(str),rater=d.judge.astype(str))))
        meta=dict(repo=repo,revision=info.sha,files=files,group='question (both turns together)')
    elif name.startswith('rapidata-'):
        crit=name.split('-')[1]
        d,meta=parquet(f'Rapidata/human-{crit}-preferences-images',
            ['prompt','votes_image1','votes_image2','model1','model2','image1_path','image2_path'])
        df=pd.DataFrame(dict(a=d.model1,b=d.model2,prompt=d.prompt.map(h),rater='',
            win=d.votes_image1.astype(float),loss=d.votes_image2.astype(float),tie=0.))
        meta['secondary_fixed_response_rater_test']='unavailable: count source does not identify raters; no invented IDs'
    elif name=='r6':
        import gzip
        records=[]
        with gzip.open('sim/n21/ratings.jsonl.gz','rt') as f:
            for line in f:
                r=json.loads(line); R=np.asarray(r['ratings'])
                for i in range(len(R)):
                    for j in range(i+1,len(R)):
                        cmp=np.sign(R[i]-R[j])
                        records.append((r['models'][i],r['models'][j],r['id'],'',float(sum(cmp>0)),float(sum(cmp<0)),float(sum(cmp==0))))
        df=pd.DataFrame(records,columns=['a','b','prompt','rater','win','loss','tie'])
        meta=json.loads(Path('sim/n21/ratings-manifest.json').read_text())
        meta['label_type']='aspect-derived comparisons; not direct human votes'
    else:
        from sim.n21 import r7_sources as D
        if name=='summarize':
            d=D.summarize_comparisons(); prompt=d.post; rater=d.worker
        elif name=='axis':
            d=D.summarize_axis_votes(); d=d[d.criterion=='overall']; prompt=d.post; rater=d.worker
        elif name=='multipref':
            d=D.multipref_votes(); d=d[d.aspect=='overall']; prompt=d.prompt; rater=d.evaluator
        elif name=='prism':
            d=D.prism_votes(); prompt=d.conversation; rater=d.user
        else: raise ValueError(name)
        if rater.isna().any(): raise ValueError(f'Missing {name} rater identifiers')
        df=votes(pd.DataFrame(dict(a=d.a,b=d.b,y=d.y,prompt=prompt.astype(str),rater=rater.astype(str))))
        meta=dict(source=D.SOURCES['summarize' if name=='axis' else name])
    missing=df.a.isna()|df.b.isna()|df.prompt.isna()
    meta['missing_identity_rows_dropped']=int(missing.sum())
    df=df[~missing].copy()
    for c in ['a','b','prompt','rater']: df[c]=df[c].astype(str)
    same=df.a==df.b
    meta['same_model_rows_excluded']=int(same.sum())
    df=df[~same]
    if not len(df): raise ValueError('No usable votes')
    if not np.isfinite(df[['win','loss','tie']]).all().all() or (df[['win','loss','tie']]<0).any().any():
        raise ValueError('Bad counts')
    return df.reset_index(drop=True),meta
