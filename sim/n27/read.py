"""Read one complete judge configuration, with prompt bootstrap intervals."""
import argparse, concurrent.futures, csv, json, os, time
from pathlib import Path
import numpy as np
from sim.n27.metrics import analyze, logits, graph

def row_analysis(r):
    L=logits(r)
    try:
        row=analyze(L,r['correct'])
    except (ValueError, AssertionError, RuntimeError, np.linalg.LinAlgError) as error:
        # Preserve this prompt in all denominators; failed endpoints remain null.
        row=dict(graph(L),solver_error=repr(error),temperatures=[])
        for key in ['bt_top1','borda_top1','ml_top1','correct_in_ml_support','cyclic_share_kappa']:
            row[key]=None
        for tau in [.05,.1,.3]:
            t=dict(tau=tau,ipo_resolved=False,dpo_resolved=False)
            for key in ['ipo_top1','dpo_top1','exploitability_E0_ipo','exploitability_E0_dpo',
                        'regularized_gap_Etau_ipo','regularized_gap_Etau_dpo','max_real_eigenvalue']:
                t[key]=None
            row['temperatures'].append(t)
        from scipy.special import expit
        row['cycle_margin_002']=graph(expit(L)-.5,.02)['cycle']
        row['cycle_margin_005']=graph(expit(L)-.5,.05)['cycle']
        row['chosen_pair_accuracy']=float(np.mean([L[r['correct'],j]>0 for j in range(4) if j!=r['correct']]))
    row.update(id=r['id'],config=r['config'],subset=r['subset'],correct=r['correct'])
    row['no_strict_winner']=row['winner_status']!='strict'
    row['no_weak_winner']=row['winner_status']=='none'
    scores=[p[o] for p in r['pairs'] for o in ['first','reverse']]
    for key in ['cap_hit','trace_tokens','ab_mass']:
        row[key+'_mean']=float(np.mean([s[key] for s in scores]))
    row['ab_mass_below_half']=float(np.mean([s['ab_mass']<.5 for s in scores]))
    for order in ['first','reverse']:
        L=logits(r,order); row['cycle_'+order]=graph(L)['cycle']
        row['chosen_pair_accuracy_'+order]=float(np.mean([L[r['correct'],j]>0 for j in range(4) if j!=r['correct']]))
    row['ml_minus_borda']=None if row['ml_top1'] is None or row['borda_top1'] is None else row['ml_top1']-row['borda_top1']
    return row

def ci(values):
    values=np.asarray(values,float)
    if len(values)==0:return dict(n=0,mean=None,low=None,high=None,unresolved=0)
    valid=np.isfinite(values); x=values[valid]
    if len(x)==0:return dict(n=len(values),mean=None,low=None,high=None,unresolved=len(values))
    rng=np.random.default_rng(0)
    bs=np.array([np.mean(x[rng.integers(0,len(x),len(x))]) for _ in range(2000)])
    return dict(n=len(values),mean=float(x.mean()),low=float(np.quantile(bs,.025)),high=float(np.quantile(bs,.975)),unresolved=int((~valid).sum()))

def summarize(rows):
    table=[]
    for subset,rr in [('all',rows),('cyclic',[r for r in rows if r['cycle']])]:
        for metric in ['cycle','cycle_first','cycle_reverse','chosen_pair_accuracy','chosen_pair_accuracy_first',
                       'chosen_pair_accuracy_reverse','bt_top1','borda_top1','ml_top1','correct_in_ml_support',
                       'ml_minus_borda','cycle_margin_002','cycle_margin_005','cyclic_share_kappa',
                       'no_strict_winner','no_weak_winner','cap_hit_mean','trace_tokens_mean','ab_mass_mean','ab_mass_below_half']:
            table.append(dict(subset=subset,metric=metric,tau='',**ci([r[metric] for r in rr])))
        for tau in [.05,.1,.3]:
            ts=[next(t for t in r['temperatures'] if t['tau']==tau) for r in rr]
            for metric in ['ipo_top1','dpo_top1','ipo_resolved','dpo_resolved','exploitability_E0_ipo',
                           'exploitability_E0_dpo','regularized_gap_Etau_ipo','regularized_gap_Etau_dpo','max_real_eigenvalue']:
                table.append(dict(subset=subset,metric=metric,tau=tau,**ci([t[metric] for t in ts])))
    return table

def write_csv(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--exchange',required=True)
    ap.add_argument('--workers',type=int,default=8);a=ap.parse_args()
    t0=time.time();out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    def progress(f,m):
        with (out/'progress.jsonl').open('a') as h:h.write(json.dumps(dict(fraction=f,metrics=m))+'\n')
    progress(0,{'phase':'control_and_coverage'})
    from sim.n27.check import tests
    tests()
    import fsspec
    fs,prefix=fsspec.core.url_to_fs(a.exchange.rstrip('/')+'/'+a.config)
    paths=fs.glob(prefix+'/*.json'); records=[]; sources=[]
    for path in paths:
        with fs.open(path) as f:d=json.load(f)
        assert d['identity']['config']==a.config
        records+=d['records'];sources.append(dict(path=path,identity=d['identity'],result=d['result']))
    from sim.n27.data import load_items
    expected={r['id'] for r in load_items()}; ids=[r['id'] for r in records]
    if len(ids)!=len(set(ids)) or set(ids)!=expected:
        (out/'coverage.json').write_text(json.dumps(dict(expected=len(expected),observed=len(ids),unique=len(set(ids)),
            missing=sorted(expected-set(ids)),extra=sorted(set(ids)-expected))))
        raise RuntimeError('Incomplete or duplicate prompt coverage; no valid final result')
    formats=sorted({(s['identity'].get('engine','vLLM'),s['identity'].get('dtype','bfloat16'),s['identity'].get('device','H100')) for s in sources})
    if len(formats)!=1:raise RuntimeError('Mixed engine/precision in one configuration; report separately')
    records.sort(key=lambda r:r['id']);rows=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,row in enumerate(pool.map(row_analysis,records,chunksize=4)):
            rows.append(row)
            if i%100==0:progress(.05+.85*i/len(records),{'analyzed':i+1})
    (out/'prompt_metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (out/'sources.json').write_text(json.dumps(sources,indent=2))
    table=summarize(rows); write_csv(out/'summary.csv',table)
    joint=[dict(winner_status=w,cycle=c,count=sum(r['winner_status']==w and r['cycle']==c for r in rows),
                **ci([r['winner_status']==w and r['cycle']==c for r in rows]))
           for w in ['strict','weak_only','none'] for c in [False,True]]
    write_csv(out/'winner_cycle.csv',joint)
    def get(metric,subset='all',tau=''):
        return next(r for r in table if r['metric']==metric and r['subset']==subset and r['tau']==tau)
    primary=a.config=='Qwen3.5-27B-on'
    metrics=dict(items=len(rows),label_agreement=get('chosen_pair_accuracy')['mean'],cycle_incidence=get('cycle')['mean'],
        cycle_incidence_27b=get('cycle')['mean'] if primary else None,
        ml_minus_borda_top1_accuracy_on_cyclic=get('ml_minus_borda','cyclic')['mean'] if primary and get('ml_minus_borda','cyclic')['unresolved']==0 else None,
        cap_hit_share=get('cap_hit_mean')['mean'],ab_mass_below_half=get('ab_mass_below_half')['mean'],
        trace_tokens_mean=get('trace_tokens_mean')['mean'],control_pass=1.,bt_borda_agreement=float(np.mean([r['bt_top1'] is not None and r['borda_top1'] is not None and abs(r['bt_top1']-r['borda_top1'])<1e-7 for r in rows])),
        cyclic_prompts=sum(r['cycle'] for r in rows),numerical_failures=sum('solver_error' in r for r in rows),coverage=1.)
    state=dict(config=a.config,measurement_format=dict(zip(['engine','dtype','device'],formats[0])),label_agreement_definition='fraction of chosen-versus-rejected comparisons won after order-logit averaging',exploitability_E0=get('exploitability_E0_dpo',tau=.1)['mean'],
        regularized_gap_Etau=get('regularized_gap_Etau_dpo',tau=.1)['mean'],
        max_real_eigenvalue=get('max_real_eigenvalue',tau=.1)['mean'],oscillation_amplitude=None,
        cyclic_share_kappa=get('cyclic_share_kappa')['mean'],scope='per-prompt endpoints; alpha=16 DPO Jacobian',
        source_runs=len(sources),wall_seconds=time.time()-t0)
    # Source inference cost is already recorded on those arms. This reader uses zero accelerator hours.
    result=dict(metrics=metrics,state=state,cost=0.,tracking_url='')
    (out/'result.json').write_text(json.dumps(result,indent=2))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['borda_top1','bt_top1','ml_top1','ipo_top1','dpo_top1']
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),sharey=True)
    for ax,subset in zip(axes,['all','cyclic']):
        vals=[get(n,subset,.1 if n in ['ipo_top1','dpo_top1'] else '') for n in names]
        for i,v in enumerate(vals):
            if v['mean'] is not None:ax.errorbar(i,v['mean'],yerr=[[v['mean']-v['low']],[v['high']-v['mean']]],fmt='o',color='#0072B2',capsize=3)
        ax.set_xticks(range(5),['Borda','BT','Lottery','IPO','DPO'],rotation=20);ax.set_ylim(0,1)
        ax.set_title(subset+' prompts');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Top-1 ground-truth accuracy');fig.suptitle(a.config+'; IPO/DPO tau=0.1')
    fig.tight_layout();fig.savefig(out/'accuracy.png',dpi=180);fig.savefig(out/'accuracy.pdf');plt.close(fig)
    c=get('cycle');delta=get('ml_minus_borda','cyclic')
    text=f'''# E4 / {a.config}\n\nMeasured on {len(rows)} RewardBench2 non-tie prompts using {formats[0][0]} / {formats[0][1]} / {formats[0][2]}. Cycle incidence {c['mean']:.6f}, prompt-bootstrap 95% interval [{c['low']:.6f}, {c['high']:.6f}]. Cyclic prompts: {metrics['cyclic_prompts']}.\n\nMaximal-lottery minus Borda top-1 accuracy on cyclic prompts: {delta['mean']}, interval [{delta['low']}, {delta['high']}]. Full table: summary.csv; prompt data: prompt_metrics.jsonl; joint flags: winner_cycle.csv.\n\nExact ties create no graph edge. Top-1 ties receive fractional credit. Fixed-point targets do not establish dynamic convergence. The prior-work statistic is reproduced with different judges and the frozen R5 prompt; its 4.9%/6.7% figures are contextual, not matched-model controls.\n'''
    (out/'SUMMARY.md').write_text(text)
    ef,ep=fsspec.core.url_to_fs(a.exchange.rstrip('/')+'/reads/'+a.config+'.json')
    with ef.open(ep,'w') as f:json.dump(dict(result=result,summary=table,joint=joint),f)
    progress(1,metrics);print(json.dumps(result))
if __name__=='__main__':main()
