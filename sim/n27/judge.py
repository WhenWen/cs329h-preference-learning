"""RewardBench2 vLLM judge; four responses, all pairs and both orders."""
import argparse, gzip, hashlib, json, math, os, time
from itertools import combinations
from pathlib import Path
from sim.n27.data import load_items, model_revision, render, REVISION
SAMPLING=dict(temperature=1.,top_p=.95,top_k=20,min_p=0.,presence_penalty=1.5,repetition_penalty=1.)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--judge',required=True); ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--count',type=int,default=24); ap.add_argument('--tp',type=int,default=1)
    ap.add_argument('--thinking',action='store_true'); ap.add_argument('--chunk',type=int,default=12)
    ap.add_argument('--exchange',required=True); ap.add_argument('--check',action='store_true')
    a=ap.parse_args(); t0=time.time(); out=Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True,exist_ok=True)
    def progress(f,m):
        with (out/'progress.jsonl').open('a') as fobj: fobj.write(json.dumps({'fraction':f,'metrics':m})+'\n')
    progress(0,{'phase':'data'})
    items=load_items()[a.start:a.start+a.count]; assert len(items)==a.count
    revision=model_revision(a.judge)
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.judge,revision=revision,token=False,trust_remote_code=False)
    ab=[tok.encode(x,add_special_tokens=False) for x in ['A','B']]
    assert all(len(x)==1 for x in ab) and ab[0]!=ab[1]; A,B=[x[0] for x in ab]
    tasks=[]
    for item in items:
        for i,j in combinations(range(4),2):
            for order,(u,v) in enumerate(((i,j),(j,i))):
                text=tok.apply_chat_template([{'role':'user','content':render(item,u,v)}],tokenize=False,
                    add_generation_prompt=True,enable_thinking=a.thinking)
                assert text.endswith('<think>\n') if a.thinking else text.endswith('<think>\n\n</think>\n\n')
                key=f'0|{a.judge}|{item["id"]}|{i}|{j}|{order}'
                tasks.append({'id':item['id'],'i':i,'j':j,'order':order,'text':text,
                    'seed':int(hashlib.sha256(key.encode()).hexdigest()[:8],16),
                    'tokens':tok.encode(text,add_special_tokens=False)})
    mode='on' if a.thinking else 'off'; config=a.judge.split('/')[-1]+'-'+mode
    identity=dict(config=config,revision=revision,data_revision=REVISION,start=a.start,count=a.count,
                  seed=0,readout='exact_AB_token_logprobs',version=1)
    import fsspec
    fs,checkpoint=fsspec.core.url_to_fs(os.environ['LOOP_GCS_DIR'].rstrip('/')+'/keep/n27/checkpoint.json')
    records=[]
    if fs.exists(checkpoint):
        with fs.open(checkpoint) as h: saved=json.load(h)
        assert saved['identity']==identity; records=saved['records']
    done={r['id'] for r in records}; todo=[it for it in items if it['id'] not in done]
    maxlen=max(len(t['tokens']) for t in tasks)+(4096 if a.thinking else 0)+64
    progress(.02,{'phase':'load','max_model_len':maxlen,'resumed':len(done)})
    import torch, vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    # Unlike a top-k fallback, this requests the true raw probabilities for both labels.
    read_params=SamplingParams(max_tokens=1,temperature=0.,logprob_token_ids=[A,B],seed=0)
    llm=LLM(model=a.judge,revision=revision,tokenizer_revision=revision,dtype='bfloat16',
        tensor_parallel_size=a.tp,seed=0,max_model_len=maxlen,enable_prefix_caching=True,
        gpu_memory_utilization=.92,max_logprobs=2,max_num_seqs=128,
        limit_mm_per_prompt={'image':0,'video':0},trust_remote_code=False,
        enforce_eager=a.tp>1,gdn_prefill_backend='triton')
    load_seconds=time.time()-t0
    tracepath=out/'traces.jsonl.gz'
    # Trace files also live durably per chunk, so retries preserve the actual sampled evidence.
    for start in range(0,len(todo),a.chunk):
        chunk=todo[start:start+a.chunk]; ids={it['id'] for it in chunk}; ct=[t for t in tasks if t['id'] in ids]
        answers=[]; gens=[]
        if a.thinking:
            gens=llm.generate([TokensPrompt(prompt_token_ids=t['tokens']) for t in ct],
                [SamplingParams(max_tokens=4096,stop=['</think>'],seed=t['seed'],skip_special_tokens=False,**SAMPLING) for t in ct],use_tqdm=False)
        for k,t in enumerate(ct):
            if a.thinking:
                g=gens[k].outputs[0]; trace=g.text.split('</think>')[0]; cap=g.finish_reason=='length'
                closed=t['text']+trace+('\n' if cap and not trace.endswith('\n') else '')+'</think>\n\n'
                answers.append(tok.encode(closed,add_special_tokens=False))
                t.update(trace=trace,trace_tokens=len(g.token_ids),cap_hit=cap,finish=g.finish_reason)
            else:
                answers.append(t['tokens']); t.update(trace='',trace_tokens=0,cap_hit=False,finish='none')
        reads=llm.generate([TokensPrompt(prompt_token_ids=x) for x in answers],read_params,use_tqdm=False)
        scores={}; traces=[]
        for t,r in zip(ct,reads):
            g=r.outputs[0]; lp=g.logprobs[0]
            if A not in lp or B not in lp: raise RuntimeError('Exact A/B probability absent')
            la,lb=lp[A].logprob,lp[B].logprob
            assert math.isfinite(la) and math.isfinite(lb)
            score=dict(logprob_a=la,logprob_b=lb,logit=la-lb,ab_mass=math.exp(la)+math.exp(lb),
                verdict='A' if la>lb else 'B' if lb>la else 'tie',top_token=tok.decode(g.token_ids),
                trace_tokens=t['trace_tokens'],cap_hit=t['cap_hit'],seed=t['seed'],finish=t['finish'])
            scores[t['id'],t['i'],t['j'],t['order']]=score
            traces.append(dict(id=t['id'],i=t['i'],j=t['j'],order=t['order'],trace=t['trace'],score=score))
        tracebytes=gzip.compress((''.join(json.dumps(t)+'\n' for t in traces)).encode())
        with tracepath.open('ab') as f:f.write(tracebytes)
        tracekey=checkpoint.rsplit('/',1)[0]+'/traces-'+hashlib.sha256('|'.join(sorted(ids)).encode()).hexdigest()[:16]+'.jsonl.gz'
        with fs.open(tracekey,'wb') as f:f.write(tracebytes)
        for it in chunk:
            pairs=[dict(i=i,j=j,first=scores[it['id'],i,j,0],reverse=scores[it['id'],i,j,1]) for i,j in combinations(range(4),2)]
            records.append(dict(id=it['id'],source_id=it['source_id'],subset=it['subset'],correct=it['correct'],permutation=it['permutation'],
                                config=config,judge=a.judge,thinking=a.thinking,pairs=pairs))
        with fs.open(checkpoint,'w') as f:json.dump(dict(identity=identity,records=records),f)
        (out/'matrices.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        progress(.05+.94*len(records)/len(items),{'items':len(records),'load_seconds':load_seconds,
                'seconds_per_item':(time.time()-t0-load_seconds)/max(1,len(records)-len(done))})
    assert len(records)==len(items)
    ss=[p[o] for r in records for p in r['pairs'] for o in ['first','reverse']]
    import numpy as np
    metrics=dict(items=len(records),exact_ab_share=1.,ab_mass_median=float(np.median([s['ab_mass'] for s in ss])),
        ab_mass_min=min(s['ab_mass'] for s in ss),ab_mass_below_half=float(np.mean([s['ab_mass']<.5 for s in ss])),
        cap_hit_share=float(np.mean([s['cap_hit'] for s in ss])),trace_tokens_mean=float(np.mean([s['trace_tokens'] for s in ss])),
        load_seconds=load_seconds,seconds_per_item=(time.time()-t0-load_seconds)/max(1,len(todo)),
        cycle_incidence_27b=None,ml_minus_borda_top1_accuracy_on_cyclic=None)
    state=dict(identity,exploitability_E0=None,regularized_gap_Etau=None,max_real_eigenvalue=None,
        oscillation_amplitude=None,cyclic_share_kappa=None,stage='raw inference; CPU reader computes policy statistics',
        vllm=vllm.__version__,torch=torch.__version__,tp=a.tp,max_model_len=maxlen)
    result=dict(metrics=metrics,state=state,cost=a.tp*(time.time()-t0)/3600,tracking_url='')
    (out/'result.json').write_text(json.dumps(result,indent=2))
    (out/'matrices.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    if a.check and metrics['ab_mass_median']<=.5:
        raise RuntimeError('Qualification answer-slot mass is below 0.5')
    ef,ep=fsspec.core.url_to_fs(a.exchange.rstrip('/')+'/'+config+f'/{a.start:04d}.json')
    with ef.open(ep,'w') as f:json.dump(dict(identity=identity,records=records,result=result),f)
    progress(1,metrics); print(json.dumps(result))
if __name__=='__main__': main()
