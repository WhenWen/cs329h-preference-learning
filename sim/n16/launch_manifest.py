"""Build launch requests only; no numerical experiment runs here."""
JUDGES = [
    ('q15','Qwen/Qwen2.5-1.5B-Instruct',4,4),
    ('q3','Qwen/Qwen2.5-3B-Instruct',2,2),
    ('phi','microsoft/Phi-3.5-mini-instruct',2,2),
    ('q7','Qwen/Qwen2.5-7B-Instruct',2,1),
    ('olmo','allenai/OLMo-2-1124-7B-Instruct',2,1),
]

def arms():
    requests=[{'name':'n16-position-control','command':'bash sim/n16/run.sh check','chips':1,'device':'cpu',
               'setup':'Analytic BT, RPS, Borda/Condorcet, additive-position cancellation, full-sample denominator and orientation controls. Exclude synthetic metrics from empirical predictions.',
               'budget':1,'seed':0,'expected':{'metric':'control_pass','value':1.,'tolerance':0.}}]
    seen=set()
    for short,judge,mt_size,alpaca_size in JUDGES:
        for dataset,total,size in [('mt',160,mt_size),('alpaca',200,alpaca_size)]:
            first=1 if dataset=='mt' and short in ('q15','q3') else 0
            for start in range(first,total,size):
                count=min(size,total-start)
                command=f'env N16_THREADS=64 bash sim/n16/run.sh cpu --judge {judge} --dataset {dataset} --start {start} --count {count} --dtype float32 --threads 64 --workers 1'
                requests.append({'name':f'n16-{short}-{dataset}-{start:03d}-{count}', 'command':command,'chips':8,'device':'cpu','budget':1,'seed':0,
                                 'setup':f'{judge}, frozen {dataset} items {start} through {start+count-1}; exact float32 A/B probabilities in both orders, paired-logit primary kappa, probability-average decision metrics, fitted position offset, durable checkpoints. Full sampled denominator retained for context exclusions.'})
                for item in range(start,start+count):
                    key=(judge,dataset,item)
                    if key in seen:raise ValueError('Overlapping cells')
                    seen.add(key)
    # Retained complete-shard pilots are already submitted, not rerun here.
    seen.add(('Qwen/Qwen2.5-1.5B-Instruct','mt',0))
    seen.add(('Qwen/Qwen2.5-3B-Instruct','mt',0))
    assert len(seen)==5*360
    return requests
