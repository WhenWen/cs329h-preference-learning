"""Write configuration only; no numerical work or inference."""
import json
from pathlib import Path
EXCHANGE='s3://marin-us-east-04a/kaiyuew/research-loop/n27-j0552'
TOTAL=1763

def make():
    arms=[dict(name='n27-analytic-data-control',command='bash sim/n27/cpu.sh sim.n27.check',chips=1,device='cpu',
        setup='Known BT, RPS, tied four-cycle, permutation and full anonymous RewardBench2 controls',budget=.33,seed=0,
        expected=dict(metric='control_pass',value=1.,tolerance=0.))]
    # Main prediction configurations first; all independent shards submitted together.
    configs=[('Qwen3.5-27B',True,1,24),('Qwen3.5-9B',True,1,40),('Qwen3.5-122B-A10B',True,4,24)]
    configs += [(model,False,tp,128 if tp==1 else 64) for model,tp in [
        ('Qwen3.5-0.8B',1),('Qwen3.5-2B',1),('Qwen3.5-4B',1),('Qwen3.5-9B',1),
        ('Qwen3.5-27B',1),('Qwen3.5-35B-A3B',2),('Qwen3.5-122B-A10B',4),('Qwen3.8-27B',1)]]
    for model,thinking,tp,size in configs:
        mode='on' if thinking else 'off'; config=model+'-'+mode
        # Qualification r16691 writes the first two 9B-on prompts to the same exchange.
        first=2 if model=='Qwen3.5-9B' and thinking else 0
        for start in range(first,TOTAL,size):
            count=min(size,TOTAL-start); chunk=min(count,24 if thinking else 32)
            cmd=f'bash sim/n27/gpu.sh --judge Qwen/{model} --start {start} --count {count} --tp {tp} --chunk {chunk} --exchange {EXCHANGE}'
            if thinking:cmd+=' --thinking'
            arms.append(dict(name=f'n27-{config}-{start:04d}',command=cmd,chips=tp,device='h100-east',
                setup=f'RewardBench2 full non-tie panel, {config}, prompt indices [{start},{start+count}); six pairs, both orders, exact A/B logits; starts only after successful readout qualification',budget=.33,seed=0,after=['r16691','r16708']))
    for model,thinking,tp,size in configs:
        config=model+('-on' if thinking else '-off')
        arms.append(dict(name='n27-final-read-'+config,
            command=f'bash sim/n27/cpu.sh sim.n27.read --config {config} --workers 8 --exchange {EXCHANGE}',
            chips=2,device='cpu-short-east',setup=f'All 1763 unique prompts of {config}; CPU aggregation, exact lottery and fixed points, prompt bootstrap CIs; requires complete coverage',budget=.33,seed=0))
    return arms

if __name__=='__main__':
    arms=make();Path('sim/n27/launch.json').write_text(json.dumps(dict(arms=arms),indent=2)+'\n')
    print(json.dumps(dict(arms=len(arms),gpu_arms=sum(a['device']=='h100-east' for a in arms),configs=11,items_per_config=TOTAL)))
