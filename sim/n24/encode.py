"""H100 load/encode/throughput feasibility check; not a dynamics result."""
import hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
import wandb
from transformers import AutoTokenizer,AutoModelForMultimodalLM

MODEL='Qwen/Qwen3.5-0.8B'; REV='2fc06364715b967f1860aea9cf38778875588b17'
def main():
    start=time.monotonic();out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    def progress(f,m):
        with (out/'progress.jsonl').open('a') as h:h.write(json.dumps({'fraction':f,'metrics':m})+'\n')
    assert torch.cuda.is_available(),'H100 required'
    torch.manual_seed(0);torch.set_num_threads(4)
    run=wandb.init(project='cs329h-cycles',name=os.environ['LOOP_RUN_ID'],mode='online',config={'node':'n24','purpose':'encoding and feasibility','model':MODEL,'revision':REV,'seed':0})
    if run.settings.mode!='online':raise RuntimeError('Online W&B required')
    progress(0,{'online_tracking':1})
    d=Path('sim/n24/data');bundle=json.loads((d/'panel.json').read_text());rows=bundle['panel']
    raw=(d/'items.json').read_bytes();sha=hashlib.sha256(raw).hexdigest();items={r['id']:r for r in json.loads(raw)['items']}
    panel=[]
    for row in rows:
        item=items[row['id']];assert row['models']==item['models'] and row['responses']==item['responses']
        panel.append({'id':row['id'],'judge':row['judge'],'stratum':row['stratum'],'text':item})
    cached=np.load(d/'features.npz',allow_pickle=False);old={str(v):i for i,v in enumerate(cached['ids'])}
    M=len(panel)
    common=dict(revision=REV,token=False,trust_remote_code=False)
    tok=AutoTokenizer.from_pretrained(MODEL,**common)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model,info=AutoModelForMultimodalLM.from_pretrained(MODEL,**common,dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa',output_loading_info=True)
    assert not info.get('missing_keys') and not info.get('mismatched_keys'),info
    model.eval();model.requires_grad_(False)
    tasks=[];features={};lengths=[];reused=0
    for i,row in enumerate(panel):
        for j,answer in enumerate(row['text']['responses']):
            if row['id'] in old:
                oi=old[row['id']];assert cached['mask'][oi,j]
                features[i,j]=cached['features'][oi,j];reused+=1
                continue
            messages=[{'role':'user','content':row['text']['instruction']},{'role':'assistant','content':answer}]
            text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=False,enable_thinking=False)
            ids=tok.encode(text,add_special_tokens=False)
            if len(ids)>8192:raise RuntimeError(f'Candidate exceeds feasibility context budget: {row["id"]}/{j}, {len(ids)} tokens; no truncation')
            tasks.append((len(ids),i,j,ids))
    tasks.sort()
    for pos in range(0,len(tasks),4):
        batch=tasks[pos:pos+4]
        tokens=tok.pad({'input_ids':[r[3] for r in batch]},padding=True,return_tensors='pt').to('cuda')
        with torch.no_grad():
            outputs=model(**tokens,use_cache=False,logits_to_keep=1,output_hidden_states=True)
            hidden=outputs.hidden_states[-1]
            last=tokens.attention_mask.sum(1)-1
            h=hidden[torch.arange(len(batch),device='cuda'),last].float().cpu().numpy()
        for z,row in enumerate(batch):features[row[1],row[2]]=h[z];lengths.append(row[0])
        if pos%40==0:
            elapsed=time.monotonic()-start
            progress(.05+.8*(pos+len(batch))/len(tasks),{'encoded':pos+len(batch),'elapsed_seconds':elapsed})
            run.log({'encoded':pos+len(batch),'elapsed_seconds':elapsed})
        if time.monotonic()-start>1100:raise RuntimeError('Encoding exceeds 20-minute shard budget')
    dim=len(next(iter(features.values())));arr=np.zeros((M,8,dim),np.float32);mask=np.zeros((M,8),bool)
    for (i,j),v in features.items():arr[i,j]=v;mask[i,j]=True
    np.savez_compressed(out/'features_rev74.npz',features=arr,mask=mask,ids=np.array([r['id'] for r in panel]),judges=np.array([r['judge'] for r in panel]))
    del model;torch.cuda.empty_cache()
    f=torch.tensor(arr,device='cuda');m=torch.tensor(mask,device='cuda');f=torch.nn.functional.layer_norm(f,(dim,))
    head=torch.nn.Sequential(torch.nn.Linear(dim,64),torch.nn.Tanh(),torch.nn.Linear(64,1)).cuda()
    opt=torch.optim.Adam(head.parameters(),lr=.001)
    target=torch.randn(M,8,device='cuda');torch.cuda.synchronize();bench=time.monotonic()
    for k in range(200):
        opt.zero_grad();loss=((head(f).squeeze(-1)-target)**2)[m].mean();loss.backward();opt.step()
        if k%50==0:run.log({'benchmark_loss':loss.item(),'benchmark_step':k})
    torch.cuda.synchronize();step=(time.monotonic()-bench)/200
    metrics={'encoding_pass':1,'encoded_prompts':M,'encoded_candidates':len(features),'reused_candidates':reused,'head_step_seconds':step,'projected_2000_refresh_10_steps_seconds':20000*step,'neural_tabular_label_agreement':None,'label_agreement':None}
    state={k:None for k in ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa']}
    state.update({'model':MODEL,'revision':REV,'feature_dimension':dim,'max_tokens_new_candidates':max(lengths,default=0),'text_sha256':sha,'note':'Feasibility only; no neural dynamics claim'})
    (out/'result.json').write_text(json.dumps({'metrics':metrics,'state':state,'cost':(time.monotonic()-start)/3600,'tracking_url':run.url},indent=2));progress(1,metrics);run.finish()
if __name__=='__main__':main()
