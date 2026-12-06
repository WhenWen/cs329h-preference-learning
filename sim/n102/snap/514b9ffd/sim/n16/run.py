"""Sharded judge experiment. Writes raw matrices and a small result contract."""
import argparse, concurrent.futures, hashlib, json, os, time
from itertools import combinations
from pathlib import Path
import numpy as np
from sim.n16.analysis import matrix_stats, order_matrices, position_views
from sim.n16.check import tests
from sim.n16.scorer import Judge, ContextOverflow


def summarize(records, requested=None):
    av=[r['stats']['average'] for r in records]
    orders=[r['stats'][o] for r in records for o in ('first','reverse')]
    agreements=[y for r in records for y in r['human_agreements']]
    decisive=[y for r in records for y in r['human_agreements_decisive']]
    result={'items':len(records),'share_no_condorcet':float(np.mean([s['no_condorcet'] for s in av])),
            'share_no_condorcet_single_order':float(np.mean([s['no_condorcet'] for s in orders])),
            'share_no_condorcet_first':float(np.mean([r['stats']['first']['no_condorcet'] for r in records])),
            'share_no_condorcet_reverse':float(np.mean([r['stats']['reverse']['no_condorcet'] for r in records])),
            'share_no_weak_condorcet':float(np.mean([s['no_weak_condorcet'] for s in av])),
            'share_borda_outside_support':float(np.mean([s['borda_outside_support'] for s in av])),
            'cyclic_share_kappa':float(np.mean([r['stats']['logit_average']['cyclic_share_kappa'] for r in records])),
            'cyclic_share_kappa_probability_average':float(np.mean([s['cyclic_share_kappa'] for s in av])),
            'share_no_condorcet_logit_average':float(np.mean([r['stats']['logit_average']['no_condorcet'] for r in records])),
            'position_logit_offset':float(np.mean([r['position_fit']['position_offset'] for r in records])),
            'position_logit_offset_abs':float(np.mean([abs(r['position_fit']['position_offset']) for r in records])),
            'l1_borda_maximal_lottery':float(np.mean([s['l1_borda_maximal_lottery'] for s in av])),
            'position_swap_mae':float(np.mean([r['swap_mae'] for r in records])),
            'position_swap_sign_agreement':float(np.mean([r['swap_sign_agreement'] for r in records])),
            'human_majority_agreement':float(np.mean(agreements)) if agreements else None,
            'human_majority_agreement_decisive':float(np.mean(decisive)) if decisive else None,
            'human_pairs':len(agreements),'human_decisive_pairs':len(decisive)}
    denominator=len(records) if requested is None else requested
    if denominator<len(records) or denominator<=0:raise ValueError('Invalid full-sample denominator')
    result['requested_items']=denominator;result['excluded_items']=denominator-len(records)
    for metric in ['share_no_condorcet','share_no_condorcet_single_order','share_no_condorcet_first','share_no_condorcet_reverse','share_no_weak_condorcet','share_borda_outside_support','share_no_condorcet_logit_average']:
        conditional=result[metric]
        result[metric+'_complete_case']=conditional
        result[metric]=conditional*len(records)/denominator
        result[metric+'_upper_bound']=result[metric]+(denominator-len(records))/denominator
    return result


def make_record(item, pairs):
    matrices,logits,fit=position_views(len(item['models']),pairs)
    human=[];decisive=[]
    for v in item['human_votes']:
        p=matrices['average'][v['i'],v['j']];label=.5 if abs(p-.5)<=1e-8 else float(p>.5)
        human.append(float(label==v['majority']))
        if v['majority']!=.5:decisive.append(float(label==v['majority']))
    diffs=[abs(r['first']['p_a']-(1-r['reverse']['p_a'])) for r in pairs]
    signs=[float((r['first']['p_a']>.5)==(r['reverse']['p_a']<.5)) for r in pairs]
    return {'id':item['id'],'dataset':item['dataset'],'models':item['models'],'turn':item['turn'],
            'pairs':pairs,'matrices':{k:v.tolist() for k,v in matrices.items()},'stats':{k:matrix_stats(v,logits.get(k)) for k,v in matrices.items()},
            'logit_matrices':{k:v.tolist() for k,v in logits.items()},'position_fit':fit,
            'swap_mae':float(np.mean(diffs)),'swap_sign_agreement':float(np.mean(signs)),
            'human_agreements':human,'human_agreements_decisive':decisive}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--judge',required=True)
    ap.add_argument('--dataset',choices=['mt','alpaca'],default='mt');ap.add_argument('--start',type=int,default=0);ap.add_argument('--count',type=int,default=4)
    ap.add_argument('--backend',default='cpu',choices=['cpu','auto']);ap.add_argument('--threads',type=int,default=8)
    ap.add_argument('--workers',type=int,default=1);ap.add_argument('--smoke',action='store_true');ap.add_argument('--dtype',default='bfloat16',choices=['bfloat16','float32'])
    a=ap.parse_args();start=time.time();out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    def progress(f,m):
        with (out/'progress.jsonl').open('a') as h:h.write(json.dumps({'fraction':f,'metrics':m})+'\n')
    progress(0,{'phase':'imports'});tests()
    raw=Path('sim/n16/items.json').read_bytes();manifest=json.loads(raw);manifest_hash=hashlib.sha256(raw).hexdigest()
    items=[x for x in manifest['items'] if x['dataset']==a.dataset][a.start:a.start+a.count]
    if len(items)!=a.count:raise ValueError('Shard extends beyond frozen panel')
    progress(.01,{'phase':'load_model'});judge=Judge(a.judge,a.backend,a.threads,a.dtype)
    (out/'model.json').write_text(json.dumps(judge.prompt_meta,indent=2));control=judge.control()
    (out/'control.json').write_text(json.dumps(control,indent=2))
    if control['correct_response_probability']<=.5:raise RuntimeError(f'Factual control failed: {control}')
    progress(.02,{'control_correct_probability':control['correct_response_probability']})
    if a.smoke:
        item=items[0]; scores=[]
        for i,j in [(0,1),(1,0)]:scores.append(judge.score_ids(judge.encode(item,i,j)))
        metrics={'control_correct_probability':control['correct_response_probability'],'control_correct_in_both_orders':control['correct_in_both_orders'],
                 'seconds_per_forward':float(np.mean([s['seconds'] for s in scores])),'max_tokens':max(s['tokens'] for s in scores),
                 'share_no_condorcet':None,'share_no_condorcet_single_order':None}
        records=[];exclusions=[];(out/'smoke.json').write_text(json.dumps(scores,indent=2))
    else:
        from sim.n16.checkpoint import open_store, open_raw_store
        identity={'analysis_version':2,'judge':a.judge,'revision':judge.meta['revision'],'manifest':manifest_hash,'dataset':a.dataset,'start':a.start,'count':a.count,'dtype':a.dtype}
        saved,save=open_store(identity);records=saved['records'];exclusions=saved['exclusions']
        raw_saved,save_raw=open_raw_store(identity)
        completed={r['id'] for r in records}|{r['id'] for r in exclusions}
        (out/'matrices.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        # Local checkpoints are also archived under keep/run by the arm contract.
        # Every completed item is written immediately, before its successor.
        for index,item in enumerate(items):
            if item['id'] in completed:continue
            if raw_saved and raw_saved['item_id']==item['id']:
                pairs=raw_saved['pairs']
            else:
                tasks=[]
                try:
                    for i,j in combinations(range(len(item['models'])),2):
                        tasks.extend([(i,j,0,judge.encode(item,i,j)),(i,j,1,judge.encode(item,j,i))])
                except ContextOverflow as e:
                    exclusions.append({'id':item['id'],'reason':'context_overflow','detail':str(e)});save(records,exclusions);continue
                def work(task):
                    i,j,order,ids=task
                    return (i,j,order),judge.score_ids(ids)
                if judge.backend=='cpu' and a.workers>1:
                    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:scored=dict(pool.map(work,tasks))
                else:scored=dict(map(work,tasks))
                pairs=[{'i':i,'j':j,'first':scored[i,j,0],'reverse':scored[i,j,1]} for i,j in combinations(range(len(item['models'])),2)]
                save_raw(item['id'],pairs)
            with (out/'raw_pairs.jsonl').open('a') as h:
                h.write(json.dumps({'identity':identity,'item_id':item['id'],'pairs':pairs})+'\n')
            record=make_record(item,pairs);records.append(record);save(records,exclusions)
            with (out/'matrices.jsonl').open('a') as h:h.write(json.dumps(record)+'\n')
            progress(.02+.97*(index+1)/len(items),summarize(records))
        (out/'exclusions.json').write_text(json.dumps(exclusions,indent=2))
        if not records:raise RuntimeError('No complete matrices; no valid experiment result')
        metrics=summarize(records,len(items));metrics.update({'excluded_items':len(exclusions),'requested_items':len(items),'control_correct_probability':control['correct_response_probability']})
    state={'judge':a.judge,'revision':judge.meta['revision'],'manifest_sha256':manifest_hash,'dataset':a.dataset,'start':a.start,'count':a.count,
           'exploitability_E0':float(np.mean([r['stats']['average']['exploitability_E0'] for r in records])) if records else None,
           'regularized_gap_Etau':float(np.mean([r['stats']['average']['regularized_gap_Etau'] for r in records])) if records else None,
           'cyclic_share_kappa':metrics.get('cyclic_share_kappa'),'max_real_eigenvalue':None,'oscillation_amplitude':None,
           'prevalence_kind':'identified lower bounds on all sampled prompts; upper bounds and complete-case fractions also reported',
           'note':'Static P only; E0 and E_tau use Borda-winner policy, tau=.1; no dynamics in n16',
           'wall_seconds':time.time()-start,'backend':judge.backend,'dtype':a.dtype,'threads':judge.threads,'cpu_model':judge.cpu_model,'analysis_version':2,'lottery_solver_revision':'exact-rational-v2'}
    devices=judge.torch.cuda.device_count() if judge.backend=='cuda' else 0
    if judge.backend=='xla':
        import torch_xla.runtime as xr
        devices=xr.global_runtime_device_count()/2
    result={'metrics':metrics,'state':state,'cost':devices*(time.time()-start)/3600,'tracking_url':None}
    (out/'result.json').write_text(json.dumps(result,indent=2));progress(1,metrics);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
