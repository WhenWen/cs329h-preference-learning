"""Aggregate certified R5 shards and publish the CPU-judge read."""
import argparse, collections, concurrent.futures, hashlib, json, os, multiprocessing
from pathlib import Path
import numpy as np
from sim.n16.early_read import classify, controls
from sim.n16.run import summarize


def read_source(s):
    import fsspec
    fs,p=fsspec.core.url_to_fs(s['store'])
    def read(name):
        with fs.open(p+'/keep/run/'+name) as f:return f.read().decode()
    return [json.loads(x) for x in read('corrected_matrices.jsonl').splitlines()],json.loads(read('lottery_changes.json'))


def pool_item(records):
    from sim.n16.analysis import matrix_stats
    first=records[0];views={}
    for order in ['average','logit_average','first','reverse']:
        P=np.mean([r['matrices'][order] for r in records],axis=0)
        views[order]={'matrix':P.tolist(),'stats':matrix_stats(P),'classification':classify(P),
                      'mean_within_judge_no_condorcet':float(np.mean([r['stats'][order]['no_condorcet'] for r in records]))}
    return {'id':first['id'],'dataset':first['dataset'],'judge':'equal_probability_mixture_of_five_CPU_judges','views':views}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',default='sim/n16/corrected_read_sources.json');ap.add_argument('--expected-shards',type=int,default=64);a=ap.parse_args()
    controls();out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True,parents=True)
    sources=json.loads(Path(a.sources).read_text());assert len(sources)==a.expected_shards
    def progress(frac,m):
        with (out/'progress.jsonl').open('a') as f:f.write(json.dumps({'fraction':frac,'metrics':m})+'\n')
    grouped={};changes=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for i,(records,delta) in enumerate(pool.map(read_source,sources),1):
            changes.extend(delta)
            for r in records:
                key=(r['judge'],r['id']);assert key not in grouped,key;grouped[key]=r
            progress(.5*i/len(sources),{'shards_read':i,'cells':len(grouped)})
    rows=[];joint=[];selected=[];judges=sorted({k[0] for k in grouped})
    for judge in judges:
        for dataset,total in [('mt',160),('alpaca',200),('all',360)]:
            records=[r for (j,_),r in grouped.items() if j==judge and (dataset=='all' or r['dataset']==dataset)]
            if not records:continue
            rows.append({'judge':judge,'dataset':dataset,**summarize(records,total)})
            for order in ['average','logit_average','first','reverse']:
                classes=[classify(r['matrices'][order]) for r in records]
                counts=collections.Counter((c['winner_status'],c['any_cycle']) for c in classes)
                joint.append({'judge':judge,'dataset':dataset,'order':order,'observed':len(records),'full_denominator':total,'unobserved':total-len(records),'joint_counts':[{'winner_status':k[0],'any_cycle':k[1],'count':v} for k,v in sorted(counts.items())], 'top_cycles':sum(c['top_cycle'] for c in classes),'lower_cycles':sum(c['lower_cycle'] for c in classes),'tie_tolerance':.001})
                if dataset!='all':
                    for r,c in zip(records,classes):
                        if c['winner_status']=='none' or c['lower_cycle']:
                            selected.append({'judge':judge,'dataset':dataset,'id':r['id'],'source_run':r['source_run'],'order':order,'classification':c,'matrix':r['matrices'][order],'stratum':'no_weak_winner' if c['winner_status']=='none' else 'winner_lower_cycle','sample_key':hashlib.sha256(('0|'+judge+'|'+r['id']+'|'+order).encode()).hexdigest()})
    chosen=[s for s in selected if s['stratum']=='no_weak_winner'];lower=collections.defaultdict(list)
    for s in selected:
        if s['stratum']=='winner_lower_cycle':lower[(s['judge'],s['order'])].append(s)
    for ss in lower.values():chosen.extend(sorted(ss,key=lambda s:s['sample_key'])[:10])
    audit={'source_arms':len({r['source_run'] for r in grouped.values()}),'cells':len(grouped),'matrices':len(changes),'support_changes':sum(c['support_changed'] for c in changes),'borda_outside_changes':sum(c['borda_outside_before']!=c['borda_outside_after'] for c in changes),'max_lottery_difference':max(c['max_lottery_difference'] for c in changes),'max_lottery_difference_unique':max(c['max_lottery_difference'] for c in changes if c['certificate']=='positive_kernel_strict_outsiders'),'max_l1_set_difference':max(c['l1_set_difference'] for c in changes),'certificates':dict(collections.Counter(c['certificate'] for c in changes)),'non_LP_statistics_invariant':True}
    by_item=collections.defaultdict(list)
    for r in grouped.values():by_item[r['id']].append(r)
    common=[rr for rr in by_item.values() if len(rr)==len(judges)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn')) as pool:
        pooled=list(pool.map(pool_item,common))
    pooled_summary=[]
    for order in ['average','logit_average','first','reverse']:
        stats=[r['views'][order]['stats'] for r in pooled]
        pooled_summary.append({'order':order,'items':len(pooled),'full_denominator':360,
                               'share_no_condorcet_lower':sum(s['no_condorcet'] for s in stats)/360,
                               'share_no_condorcet_upper':(sum(s['no_condorcet'] for s in stats)+360-len(pooled))/360,
                               'mean_within_judge_no_condorcet_common_items':float(np.mean([r['views'][order]['mean_within_judge_no_condorcet'] for r in pooled])) if pooled else None,
                               'borda_outside_support_count':sum(s['borda_outside_support'] for s in stats),
                               'kappa_mean':float(np.mean([s['cyclic_share_kappa'] for s in stats])) if stats else None})
    (out/'pooled_matrices.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in pooled))
    report={'pooled_summary':pooled_summary,'pooled_definition':'Equal probability mixture of five CPU judges, common items only; logit_average means mix their order-logit-averaged probabilities, not average judge logits. Missing prompts unknown. Not pooled with human/aspect populations.','audit':audit,'summary':rows,'joint_classification':joint,'judges':judges,'selected_dynamics_matrices':len(chosen),'solver':'exact-rational-v2','scope':'five CPU judges; eight-judge prediction status follows the identified bounds; all frozen denominators retained'}
    all_rows=[r for r in rows if r['dataset']=='all']
    bounds={}
    for key,threshold in [('share_no_condorcet',.05),('share_no_condorcet_single_order',.1)]:
        lo=float(np.median([r[key] for r in all_rows]+[0.]*(8-len(all_rows))))
        hi=float(np.median([r[key+'_upper_bound'] for r in all_rows]+[1.]*(8-len(all_rows))))
        bounds[key]={'median_lower':lo,'median_upper':hi,'threshold':threshold,'prediction':'held' if lo>=threshold else ('contradicted' if hi<threshold else 'pending')}
    report['eight_judge_prediction_bounds']=bounds
    (out/'corrected_report.json').write_text(json.dumps(report,indent=2))
    lines=['## R5 — LLM-as-judge per-prompt matrices','',
           '**Status: partial R5 read; completed CPU cells below, three larger judges pending.** The sample remains 160 MT-Bench question-turns and 200 AlpacaEval prompts per judge. Missing prompts remain unknown in every denominator.', '',
           '**Measured numerical correction:** Exact rational certificates replace floating-point lottery solves after control r3312 failed on an uneven synthetic cycle. Control r3812 passed. Across '+str(audit['matrices'])+' stored matrix/order views, the audit found '+str(audit['support_changes'])+' support changes and '+str(audit['borda_outside_changes'])+' Borda-outside changes; maximum lottery probability difference '+format(audit['max_lottery_difference'],'.3g')+' (different valid representatives can differ in non-unique games; maximum on certified unique games '+format(audit['max_lottery_difference_unique'],'.3g')+'), and maximum distance-to-equilibrium-set difference '+format(audit['max_l1_set_difference'],'.3g')+'. Raw preferences and non-LP statistics passed invariance checks.','',
           '| Judge | Observed / 360 | No Condorcet, order average | No Condorcet, single-order mean | Paired-logit κ | Borda outside exact support | MT human agreement |',
           '|---|---:|---:|---:|---:|---:|---:|']
    def percent(r,key):
        a,b=r[key],r[key+'_upper_bound']
        return f'{a:.2%}' if a==b else f'{a:.2%}–{b:.2%}'
    for r in all_rows:
        lines.append('| '+r['judge'].split('/')[-1]+' | '+str(r['items'])+' / 360 | '+percent(r,'share_no_condorcet')+' | '+percent(r,'share_no_condorcet_single_order')+' | '+format(r['cyclic_share_kappa'],'.5f')+' | '+percent(r,'share_borda_outside_support')+' | '+(format(r['human_majority_agreement'],'.2%') if r['human_majority_agreement'] is not None else 'not observed')+' ('+str(r['human_pairs'])+' pairs) |')
    lines+=['','Prevalence above uses the preregistered 1e-8 strict-winner tolerance. The separate joint winner-status × cycle tables use 1e-3 ties and include cycles below a winner. κ uses paired logit averaging. Exact support is the union of all positive equilibrium supports, replacing the previous 1e-7 mass cutoff. Human agreement includes ties; decisive-only agreement is in the JSON tables. This is not a matched GPT-4 replication.','',
            '**Eight-judge predictions, derived bounds:** '+json.dumps(bounds)+'. These are deterministic missing-data bounds, not confidence intervals. Retain the 0.60 prior for an unresolved prediction; do not extrapolate the missing larger judges from the smaller family members.','',
            '**Pooled-judge robustness:** Equal-probability mixtures of the five CPU judges are reported on their common prompts in pooled_matrices.jsonl. The composition includes three Qwen sizes, Phi and OLMo; it is a distinct preference population. No pooling with R6 aspect mixtures or R7 human votes.','',
            '**Dynamics handoff:** '+str(len(chosen))+' individual-judge matrix/order records include all no-weak-winner matrices plus a seed-0 sample of winner-with-lower-cycle matrices, kept in separate strata. Selection never supplies prevalence. Larger judges remain pending infrastructure qualification; no READY marker.','',
            '**Artifacts:** corrected_report.json (tables, joint flags and pooled comparison), lottery_changes.json (old/new support and errors), corrected_matrices.jsonl (raw scores with certified statistics), dynamics_matrices.jsonl, pooled_matrices.jsonl, and n16-certified-cpu.png/.pdf.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    (out/'lottery_changes.json').write_text(json.dumps(changes))
    (out/'corrected_matrices.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in grouped.values()))
    (out/'dynamics_matrices.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in chosen))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rr=[r for r in rows if r['dataset']=='all'];fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for i,r in enumerate(rr):
        for shift,key,color,label in [(-.12,'share_no_condorcet','#0072B2','Probability average'),(.12,'share_no_condorcet_single_order','#D55E00','Single-order mean')]:
            lo=r[key];hi=r[key+'_upper_bound'];axes[0].plot([lo,hi],[i+shift]*2,color=color,lw=4);axes[0].plot(lo,i+shift,'o',color=color,label=label if i==0 else None)
        axes[1].barh(i,r['share_borda_outside_support'],color='#009E73')
    labels=[r['judge'].split('/')[-1]+f" ({r['items']}/360)" for r in rr]
    axes[0].set_yticks(range(len(rr)),labels);axes[1].set_yticks(range(len(rr)),[])
    axes[0].set_xlabel('No strict Condorcet winner (full sample)');axes[0].legend(fontsize=8)
    axes[1].set_xlabel('Borda winner outside exact lottery support')
    fig.suptitle('R5: five CPU judges; fixed prompt samples\nOriginal winner tolerance 1e-8; missing items remain unknown')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'n16-certified-cpu.{ext}',dpi=180)
    result={'metrics':{**audit,'share_no_condorcet':None,'share_no_condorcet_single_order':None},'state':{'solver':'exact-rational-v2','exploitability_E0':None,'regularized_gap_Etau':None,'max_real_eigenvalue':None,'oscillation_amplitude':None,'cyclic_share_kappa':None,'scope':report['scope']},'cost':0,'tracking_url':None}
    (out/'result.json').write_text(json.dumps(result));progress(1,audit);print(json.dumps(report))
if __name__=='__main__':main()
