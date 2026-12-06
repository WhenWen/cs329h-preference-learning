"""Size CPU shards by the complete prompt payload; no model inference."""
import json, os
from pathlib import Path
from itertools import combinations
from sim.n27.data import load_items, render

def main():
    items=load_items();sizes=[]
    for n,it in enumerate(items):
        # UTF-8 bytes conservatively bound byte-level BPE tokens. Allow template overhead per pair.
        b=sum(len(render(it,u,v).encode())+512 for i,j in combinations(range(4),2) for u,v in [(i,j),(j,i)])
        sizes.append(dict(index=n,id=it['id'],prompt_bytes_bound=b))
    layouts={}
    for model,limit,max_items in [('0.8B',960000,32),('2B',480000,16),('4B',240000,8),('9B',120000,4)]:
        shards=[];start=0;total=0
        for n,s in enumerate(sizes):
            if n>start and (total+s['prompt_bytes_bound']>limit or n-start>=max_items):
                shards.append(dict(start=start,count=n-start,bytes_bound=total));start=n;total=0
            total+=s['prompt_bytes_bound']
        shards.append(dict(start=start,count=len(sizes)-start,bytes_bound=total))
        layouts[model]=shards
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    (out/'cpu_layout.json').write_text(json.dumps(dict(items=sizes,layouts=layouts),indent=2))
    metrics=dict(items=len(sizes),max_item_bytes=max(s['prompt_bytes_bound'] for s in sizes),
        shard_counts={k:len(v) for k,v in layouts.items()},cycle_incidence_27b=None,ml_minus_borda_top1_accuracy_on_cyclic=None)
    result=dict(metrics=metrics,state=dict(scope='CPU workload sizing; no preference measurements',exploitability_E0=None,regularized_gap_Etau=None,max_real_eigenvalue=None,oscillation_amplitude=None,cyclic_share_kappa=None),cost=0.,tracking_url='')
    (out/'result.json').write_text(json.dumps(result))
    (out/'progress.jsonl').write_text(json.dumps(dict(fraction=1,metrics=metrics))+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
