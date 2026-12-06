"""Neural inference qualification and throughput measurement, compute hosts only."""
import argparse, json, os, time
from pathlib import Path
from sim.n16.check import tests
from sim.n16.scorer import Judge

def main():
    a=argparse.ArgumentParser();a.add_argument('--judge',required=True);a.add_argument('--dtype',default='float32');a.add_argument('--threads',type=int,default=8)
    args=a.parse_args();t=time.time();out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    def progress(f,m):
        with (out/'progress.jsonl').open('a') as h:h.write(json.dumps({'fraction':f,'metrics':m})+'\n')
    progress(0,{'phase':'analysis_tests'});tests();progress(.1,{'phase':'model_load'})
    judge=Judge(args.judge,'cpu',args.threads,args.dtype);control=judge.control();progress(.5,{'correct_probability':control['correct_response_probability']})
    # Long harmless distractor text measures prefill speed; it is not a scientific item.
    item={'instruction':'What is 2 + 2? Answer with the number.', 'responses':['For context, arithmetic uses numbers. '*100+'\nThe answer is 4.','For context, arithmetic uses numbers. '*100+'\nThe answer is 999.']}
    sample=judge.score_ids(judge.encode(item,0,1))
    if control['correct_response_probability']<=.5:raise RuntimeError(f'Factual gate failed {control}')
    metrics={'control_pass':1.,'control_correct_probability':control['correct_response_probability'],'control_correct_in_both_orders':control['correct_in_both_orders'],
             'seconds_per_forward':sample['seconds'],'tokens_per_forward':sample['tokens'],
             'share_no_condorcet':None,'share_no_condorcet_single_order':None}
    state={'judge':args.judge,'dtype':args.dtype,'threads':args.threads,'wall_seconds':time.time()-t,'exploitability_E0':None,'regularized_gap_Etau':None,'max_real_eigenvalue':None,'oscillation_amplitude':None,'cyclic_share_kappa':None}
    (out/'control.json').write_text(json.dumps(control,indent=2));(out/'model.json').write_text(json.dumps(judge.prompt_meta,indent=2))
    (out/'result.json').write_text(json.dumps({'metrics':metrics,'state':state,'cost':0.,'tracking_url':None},indent=2));progress(1,metrics);print(json.dumps(metrics),flush=True)
if __name__=='__main__':main()
