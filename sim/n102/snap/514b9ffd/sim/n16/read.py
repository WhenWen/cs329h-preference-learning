"""Reader entry point: operate on fetched arm artifact directories on CPU hosts.

uv run --with matplotlib python -m sim.n16.read --input artifacts --output results
Do not run this on the gateway. Missing judges produce partial coverage, never READY.
"""
import argparse, csv, json, hashlib
from pathlib import Path
import numpy as np
from sim.n16.analysis import matrix_stats
from sim.n16.run import summarize

CPU_JUDGES=['Qwen/Qwen2.5-1.5B-Instruct','Qwen/Qwen2.5-3B-Instruct','Qwen/Qwen2.5-7B-Instruct','microsoft/Phi-3.5-mini-instruct','allenai/OLMo-2-1124-7B-Instruct']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    judges=json.loads(Path('sim/n16/judges.json').read_text());manifest=json.loads(Path('sim/n16/items.json').read_text());by_item={x['id']:x for x in manifest['items']}
    manifest_hash=hashlib.sha256(Path('sim/n16/items.json').read_bytes()).hexdigest()
    grouped={};sources=[]
    for p in sorted(a.input.rglob('matrices.jsonl')):
        result_path=p.parent/'result.json'
        if not result_path.exists():continue
        result=json.loads(result_path.read_text());state=result['state'];judge=state['judge']
        if state['revision']!=judges[judge]['revision']:raise ValueError('Mixed model revisions')
        if state['manifest_sha256']!=manifest_hash:raise ValueError('Mixed prompt manifests')
        if state.get('analysis_version')!=2:raise ValueError('Missing paired-logit analysis; reanalyze saved raw scores')
        for line in p.read_text().splitlines():
            r=json.loads(line);key=(judge,r['id'])
            if key in grouped and grouped[key]['matrices']!=r['matrices']:raise ValueError(f'Conflicting duplicate {key}')
            grouped[key]=r
        sources.append(str(p))
    if not grouped:raise RuntimeError('No completed matrices found')
    summary=[]
    for judge in judges:
        for dataset in ['mt','alpaca','all']:
            records=[r for (j,_),r in grouped.items() if j==judge and (dataset=='all' or r['dataset']==dataset)]
            if records:
                expected=360 if dataset=='all' else (160 if dataset=='mt' else 200)
                summary.append({'judge':judge,'dataset':dataset,**summarize(records,expected)})
    pooled=[]
    for group,members in [('cpu_five',CPU_JUDGES),('all_eight',list(judges))]:
        for item_id,item in by_item.items():
            keys=[(j,item_id) for j in members]
            if not all(k in grouped for k in keys):continue
            rs=[grouped[k] for k in keys]
            for order in ['first','reverse','average','logit_average']:
                P=np.mean([r['matrices'][order] for r in rs],axis=0)
                st=matrix_stats(P)
                pooled.append({'pooling':'equal-weight probability mixture across judges after specified within-judge order treatment','group':group,'members':members,'id':item_id,'dataset':item['dataset'],'order':order,'matrix':P.tolist(),'stats':st,
                               'within_judge_mean_kappa':float(np.mean([r['stats'][order]['cyclic_share_kappa'] for r in rs]))})
    with (a.output/'judge_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    (a.output/'pooled_matrices.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in pooled))
    (a.output/'coverage.json').write_text(json.dumps({'counts':{j:sum(k[0]==j for k in grouped) for j in judges},'expected_per_judge':360,'sources':sources},indent=2))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4))
    rows=[r for r in summary if r['dataset']=='all'];x=np.arange(len(rows))
    ax.bar(x-.18,[r['share_no_condorcet'] for r in rows],width=.36,color='#0072B2',label='Order average')
    ax.bar(x+.18,[r['share_no_condorcet_single_order'] for r in rows],width=.36,color='#D55E00',label='Single order (mean)')
    ax.set_xticks(x,[r['judge'].split('/')[-1].replace('-Instruct','') for r in rows],rotation=35,ha='right');ax.set_ylabel('Share without strict Condorcet winner');ax.legend();fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(a.output/f'condorcet.{ext}',dpi=180)
    print(json.dumps({'judge_dataset_rows':len(summary),'pool_matrices':len(pooled),'complete':len(grouped)==len(judges)*360,'prevalence_kind':'lower/upper bounds use full sample denominators; unobserved items are unknown'}))
if __name__=='__main__':main()
