"""Pinned public releases and auditable cross-release vote deduplication."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .experiment import flatten_tags,WINNER_OUTCOMES,write_json,hash_json

RELEASES={
 '140k':('lmarena-ai/arena-human-preference-140k','6322995ab34d7c2693e3f47dd13fa5caa0789a74'),
 '100k':('lmarena-ai/arena-human-preference-100k','72e85b3ddc9c81bf7b659d6b03d4126dfd8fb34a'),
 '55k':('lmarena-ai/arena-human-preference-55k','18c298340948c0e7f7727399fd459cca6ce0ca6f')}
COLUMNS={'id','question_id','model_a','model_b','winner','winner_model_a','winner_model_b','winner_tie',
 'language','category_tag','is_code','anony','conversation_a','conversation_b','prompt','response_a','response_b',
 'category','topic','cluster','category_name','topic_name'}

def sequence(x):
    if isinstance(x,str):
        try: return json.loads(x)
        except (ValueError,TypeError):
            try: return ast.literal_eval(x)
            except (ValueError,SyntaxError): return [x]
    if isinstance(x,(list,tuple,np.ndarray)): return list(x)
    return []

def content_text(x):
    if isinstance(x,str): return x
    if isinstance(x,(list,tuple,np.ndarray)):
        return ''.join(content_text(v) for v in x)
    if isinstance(x,dict): return str(x.get('text',x.get('content','')))
    return ''

def conversation(x):
    return [(str(m.get('role','')),content_text(m.get('content',''))) for m in sequence(x) if isinstance(m,dict)]

def conversation_key(row,reverse):
    a=conversation(row.get('conversation_a')); b=conversation(row.get('conversation_b'))
    if not a or not b:
        prompts=sequence(row.get('prompt')); ra=sequence(row.get('response_a')); rb=sequence(row.get('response_b'))
        if prompts and len(prompts)==len(ra)==len(rb):
            a=[item for q,r in zip(prompts,ra) for item in [('user',content_text(q)),('assistant',content_text(r))]]
            b=[item for q,r in zip(prompts,rb) for item in [('user',content_text(q)),('assistant',content_text(r))]]
    if not a or not b: return None
    if reverse: a,b=b,a
    return hash_json([a,b])

def normalize(row,release):
    if row.get('anony') is False or isinstance(row.get('anony'),np.bool_) and not row['anony']: return None
    a,b=str(row['model_a']),str(row['model_b'])
    if a==b: return None
    if 'winner' in row:
        w=str(row['winner']).lower()
        if w not in WINNER_OUTCOMES: raise ValueError(f'Unknown winner: {w}')
        outcome=WINNER_OUTCOMES[w]
    else:
        onehot=[int(row.get(k,0)) for k in ['winner_model_a','winner_tie','winner_model_b']]
        if sum(onehot)!=1: raise ValueError('Invalid one-hot winner')
        outcome=onehot.index(1)
    reverse=a>b
    if reverse: a,b=b,a; outcome=2-outcome
    language=row.get('language')
    if not isinstance(language,str): language='en' if release=='100k' else '__missing__'
    tags={f'tag:{k}' for k,v in flatten_tags(row.get('category_tag')).items() if v}
    code=row.get('is_code')
    if isinstance(code,(bool,np.bool_)) and code: tags.add('tag:is_code')
    for col in ['category','topic','cluster','category_name','topic_name']:
        value=row.get(col)
        if isinstance(value,str) and value.strip(): tags.add(f'tag:{release}:{col}:{value}')
    fingerprint=conversation_key(row,reverse)
    ident=row.get('id',row.get('question_id'))
    ident=None if ident is None or isinstance(ident,float) and np.isnan(ident) else str(ident)
    # Content key includes outcome: equal conversations with differing votes stay distinct.
    key=hash_json([a,b,outcome,fingerprint]) if fingerprint else None
    return {'model_a':a,'model_b':b,'outcome':outcome,'language':language,'tags':sorted(tags),
            'release':release,'vote_id':ident,'comparison_hash':fingerprint,'dedup_key':key}

def merge_normalized(releases):
    """Cross-release multiset union; preserve repeated votes within each release."""
    merged=[]; existing=defaultdict(list); audit=[]; identity={}
    for name,rows in releases:
        occurrence=Counter(); removed=0; unmatchable=0; n=0; seen_ids={}
        for row in rows:
            if row is None: continue
            n+=1; ident=row['vote_id']; key=row['dedup_key']
            if ident is not None:
                payload=(row['model_a'],row['model_b'],row['outcome'],row['comparison_hash'])
                if ident in seen_ids:
                    if seen_ids[ident]!=payload: raise ValueError(f'Conflicting ID within {name}: {ident}')
                    removed+=1; continue
                seen_ids[ident]=payload
            if key is None:
                # No comparison content: only an already verified stable-ID match can deduplicate.
                idkey=(ident,row['model_a'],row['model_b']) if ident else None
                if idkey is not None and idkey in identity:
                    old=merged[identity[idkey]]
                    if old['outcome']!=row['outcome']: raise ValueError('Cross-release ID outcome conflict')
                    removed+=1; continue
                unmatchable+=1
                # Do not merge unverifiable supplemental records into the scientific pool.
                if name!='140k': continue
                key=f'{name}:{ident}:{n}'
            occurrence[key]+=1
            if occurrence[key]<=len(existing[key]):
                old=merged[existing[key][occurrence[key]-1]]
                if old['language']=='__missing__' and row['language']!='__missing__': old['language']=row['language']
                old['tags']=sorted(set(old['tags'])|set(row['tags']))
                removed+=1
            else:
                oldindex=len(merged); merged.append(row.copy())
                # Add after each release, so repeats inside a release are preserved.
                if ident: identity[(ident,row['model_a'],row['model_b'])]=oldindex
        existing=defaultdict(list)
        for i,row in enumerate(merged):
            if row['dedup_key']: existing[row['dedup_key']].append(i)
        audit.append({'release':name,'normalized_votes':n,'duplicates_removed':removed,
                      'records_without_content_key':unmatchable,'cumulative_votes':len(merged)})
    return pd.DataFrame(merged),audit

def download_merged(out):
    from huggingface_hub import HfApi,hf_hub_download
    import pyarrow.parquet as pq
    infos={}; files=[]
    for name,(repo,revision) in RELEASES.items():
        info=HfApi(token=False).dataset_info(repo,revision=revision)
        if info.gated: raise RuntimeError(f'Gated release {repo}; no acceptance allowed')
        paths=sorted(x.rfilename for x in info.siblings if x.rfilename.endswith(('.parquet','.csv')))
        if not paths: raise RuntimeError(f'No vote files in {repo}')
        infos[name]={'repo':repo,'revision':revision,'files':paths}
        files.extend((name,repo,revision,path) for path in paths)
    def fetch(item):
        name,repo,revision,path=item
        return name,path,hf_hub_download(repo,path,revision=revision,repo_type='dataset',token=False)
    with ThreadPoolExecutor(max_workers=7) as executor: local=list(executor.map(fetch,files))
    schemas={}; raw_counts=Counter()
    def rows(name):
        for release,path,localpath in local:
            if release!=name: continue
            if path.endswith('.parquet'):
                pf=pq.ParquetFile(localpath); schemas[name]=pf.schema_arrow.names
                cols=[c for c in pf.schema_arrow.names if c in COLUMNS]
                frames=(batch.to_pandas() for batch in pf.iter_batches(batch_size=2048,columns=cols))
            else:
                schemas[name]=list(pd.read_csv(localpath,nrows=0).columns)
                frames=pd.read_csv(localpath,usecols=lambda c:c in COLUMNS,chunksize=2048)
            for frame in frames:
                raw_counts[name]+=len(frame)
                for row in frame.to_dict('records'): yield normalize(row,name)
    df,audit=merge_normalized([(name,rows(name)) for name in RELEASES])
    if df.empty: raise RuntimeError('No merged votes')
    models=sorted(set(df.model_a)|set(df.model_b)); index={m:i for i,m in enumerate(models)}
    df['i']=df.model_a.map(index); df['j']=df.model_b.map(index)
    provenance={'releases':infos,'raw_counts':dict(raw_counts),'deduplication':audit,'schemas':schemas,
                'models':models,'usable_votes':len(df),'language_fallback':'100k is English by its pinned release card; 55k unknown if absent',
                'dedup_rule':'cross-release maximum multiplicity of exact normalized conversation/model/outcome fingerprints; native ID dedup within each release; exclude supplemental records with no verifiable content key',
                'count_recipe':'empirical P=W/N; continuity logit((W+0.5)/(N+1)); ties half wins',
                'data_hash':hash_json(df[['model_a','model_b','outcome','language','tags','dedup_key']].to_dict('records'))}
    write_json(out/'results/10/merged_source.json',provenance)
    (out/'keep').mkdir(exist_ok=True)
    df.to_parquet(out/'keep/merged_votes.parquet',index=False)
    return df,models,provenance
