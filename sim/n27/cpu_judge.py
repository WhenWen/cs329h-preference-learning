"""n27 thinking-OFF CPU fp32 move; exact same frozen pair prompts and records."""
import argparse, hashlib, json, math, os, time
from itertools import combinations
from pathlib import Path
from sim.n27.data import load_items, model_revision, REVISION

def convert_score(raw, seed):
    a,b,m=raw['logit_a'],raw['logit_b'],raw['ab_mass']
    if not all(math.isfinite(x) for x in (a,b,m)) or not 0<m<=1+1e-10:
        raise ValueError('Invalid full-vocabulary A/B probabilities')
    z=max(a,b)+math.log1p(math.exp(-abs(a-b)))
    return dict(logprob_a=math.log(m)+a-z,logprob_b=math.log(m)+b-z,
        logit=a-b,ab_mass=m,verdict='A' if a>b else 'B' if b>a else 'tie',
        trace_tokens=0,cap_hit=False,seed=seed,finish='none',tokens=raw['tokens'])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--judge',required=True);ap.add_argument('--start',type=int,required=True)
    ap.add_argument('--count',type=int,required=True);ap.add_argument('--threads',type=int,default=64)
    ap.add_argument('--exchange',required=True);ap.add_argument('--check',action='store_true')
    a=ap.parse_args()
    assert a.judge in ['Qwen/Qwen3.5-'+x for x in ['0.8B','2B','4B','9B']]
    assert a.count>0 and a.start>=0
    assert a.exchange.startswith('gs://'), 'CPU move uses its accessible GCS exchange'
    t0=time.time();out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    def progress(f,m):
        with (out/'progress.jsonl').open('a') as h:h.write(json.dumps(dict(fraction=f,metrics=m))+'\n')
    progress(0,dict(phase='data',engine='HF',dtype='float32'))
    items=load_items()[a.start:a.start+a.count];assert len(items)==a.count
    config=a.judge.split('/')[-1]+'-off'
    identity=dict(config=config,revision=model_revision(a.judge),data_revision=REVISION,
        start=a.start,count=a.count,seed=0,engine='HF',device='CPU',dtype='float32',
        readout='exact_AB_full_vocabulary',version=2)
    import fsspec
    fs,cp=fsspec.core.url_to_fs(os.environ['LOOP_GCS_DIR'].rstrip('/')+'/keep/n27-cpu/checkpoint.json')
    saved=dict(identity=identity,scores={},control=None)
    if fs.exists(cp):
        with fs.open(cp) as h:saved=json.load(h)
        assert saved['identity']==identity
    scores=saved['scores']; initial=len(scores)
    def checkpoint():
        with fs.open(cp,'w') as h:json.dump(saved,h)
    from sim.n27.hf_judge import Judge
    progress(.01,dict(phase='model_load',resumed_pairs=initial))
    judge=Judge(a.judge,backend='cpu',threads=a.threads,dtype='float32')
    assert judge.device.type=='cpu'
    assert all(p.dtype==judge.torch.float32 and p.device.type=='cpu' for p in judge.model.parameters())
    if a.check and saved['control'] is None:
        saved['control']=judge.control();checkpoint()
    if a.check and saved['control']['correct_response_probability']<=.5:
        raise RuntimeError('Factual control did not prefer 4 over 999 for 2+2')
    load_seconds=time.time()-t0
    records=[]
    for it in items:
        pairs=[]
        for i,j in combinations(range(4),2):
            pair=dict(i=i,j=j)
            for order,(u,v) in enumerate(((i,j),(j,i))):
                key=f'{it["id"]}|{i}|{j}|{order}'
                if key not in scores:
                    ids=judge.encode(it,u,v)
                    seed=int(hashlib.sha256(f'0|{a.judge}|{key}'.encode()).hexdigest()[:8],16)
                    score=convert_score(judge.score_ids(ids),seed)
                    score['prompt_sha256']=hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                    scores[key]=score;checkpoint()
                    progress(.03+.95*len(scores)/(12*len(items)),dict(items_complete=len(records),pairs_scored=len(scores),
                        seconds_per_pair=(time.time()-t0-load_seconds)/max(1,len(scores)-initial)))
                pair['first' if order==0 else 'reverse']=scores[key]
            pairs.append(pair)
        records.append(dict(id=it['id'],source_id=it['source_id'],subset=it['subset'],correct=it['correct'],
            permutation=it['permutation'],config=config,judge=a.judge,thinking=False,pairs=pairs,
            engine='HF',dtype='float32',device='CPU'))
        (out/'matrices.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    assert len(scores)==12*len(items) and len(records)==len(items)
    import numpy as np
    ss=list(scores.values())
    metrics=dict(items=len(records),exact_ab_share=1.,ab_mass_median=float(np.median([s['ab_mass'] for s in ss])),
        ab_mass_min=min(s['ab_mass'] for s in ss),ab_mass_below_half=float(np.mean([s['ab_mass']<.5 for s in ss])),
        cap_hit_share=0.,trace_tokens_mean=0.,load_seconds=load_seconds,
        seconds_per_item=(time.time()-t0-load_seconds)/max(1,len(items)-initial/12),
        cycle_incidence_27b=None,ml_minus_borda_top1_accuracy_on_cyclic=None)
    if a.check:
        metrics['control_pass']=1.
        metrics['control_correct_probability']=saved['control']['correct_response_probability']
        if metrics['ab_mass_median']<=.5:raise RuntimeError('Qualification A/B mass below .5')
    state=dict(identity,exploitability_E0=None,regularized_gap_Etau=None,max_real_eigenvalue=None,
        oscillation_amplitude=None,cyclic_share_kappa=None,stage='raw inference; existing CPU reader computes endpoints',
        wall_seconds=time.time()-t0,threads=judge.threads,
        model_meta={k:v for k,v in judge.prompt_meta.items() if k not in ['instruction','chat_template']},
        source_run=os.environ['LOOP_RUN_ID'])
    result=dict(metrics=metrics,state=state,cost=0.,tracking_url='')
    ef,ep=fsspec.core.url_to_fs(a.exchange.rstrip('/')+'/'+config+f'/{a.start:04d}.json')
    with ef.open(ep,'w') as h:json.dump(dict(identity=identity,records=records,result=result),h)
    (out/'result.json').write_text(json.dumps(result,indent=2))
    progress(1,metrics);print(json.dumps(result))
if __name__=='__main__':main()
