"""Complete-panel n22 assembly. Inputs fetched by reader; execute on compute only."""
import argparse,json,os
from pathlib import Path
import numpy as np
from sim.n22.robustness import groups,flags,bootstrap,write_result,progress
from sim.n22.estimands import probability_trace_matrix

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',required=True)
    ap.add_argument('--allow-partial-traces',action='store_true');a=ap.parse_args()
    root=Path(a.inputs);out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    progress(out,0,{'phase':'read'})
    summaries={};baseline={};baseline_matrices={};precision={};trace={};provenance=[]
    for path in sorted(root.rglob('result.json')):
        r=json.loads(path.read_text());s=r.get('state',{});folder=path.parent
        if (folder/'bootstrap-summary.json').exists():
            b=json.loads((folder/'bootstrap-summary.json').read_text());g=b['group'];key=(g['judge'],g['mode'],g['dataset'])
            if key in summaries:raise ValueError(f'Duplicate bootstrap panel {key}')
            if b['missing_ids'] and g['dataset']=='mt':raise ValueError(f'Incomplete baseline {key}: {b["missing_ids"]}')
            summaries[key]=b
            for br in map(json.loads,(folder/'baseline.jsonl').read_text().splitlines()):
                baseline_matrices[key+(br['id'],)]=br['matrices']['logit_average']
            for row in map(json.loads,(folder/'prompt-flags.jsonl').read_text().splitlines()):
                if row['view']=='logit_average':baseline[key+(row['id'],)]=row
        elif s.get('mode')=='eight_trace_logit_mean' or (s.get('engine')=='hf' and s.get('dtype')=='float32' and s.get('mode')=='off'):
            target=trace if s.get('mode')=='eight_trace_logit_mean' else precision
            for row in map(json.loads,(folder/'matrices.jsonl').read_text().splitlines()):
                key=(s['judge'],row['id'])
                if key in target:raise ValueError(f'Duplicate prompt {key}')
                target[key]=row
        provenance.append(str(path))
    control=summaries.get(('Qwen/Qwen3.5-0.8B','off','mt'))
    if not control or abs(control['summaries'][0]['share_no_condorcet']-.43125)>1e-12:raise RuntimeError('Real-data control does not reproduce r13440')
    expected={(g['judge'],g['mode'],g['dataset']) for g in groups()}
    if set(summaries)!=expected:raise ValueError(f'Missing bootstrap panels {expected-set(summaries)}')
    mt_ids=next(g['expected_ids'] for g in groups() if g['dataset']=='mt')
    judges=['Qwen/Qwen3.5-27B','Qwen/Qwen3.5-122B-A10B','Qwen/Qwen3.8-27B']
    for judge in judges:
        if {i for j,i in precision if j==judge}!=set(mt_ids):raise ValueError(f'Incomplete precision {judge}')
    for judge in judges[:2]:
        if {i for j,i in trace if j==judge}!=set(mt_ids) and not a.allow_partial_traces:raise ValueError(f'Incomplete trace mean {judge}')
    table=[];paired=[];metric_a=None
    for mode,target,js in [('fp32',precision,judges),('eight_trace_probability_mean',trace,judges[:2]),('eight_trace_logit_sensitivity',trace,judges[:2])]:
        for judge in js:
            diffs=[];new=[];old=[];flips=0;winner_flips=0;edge_flips=0;max_dp=0.
            matched_ids=[id for id in mt_ids if (judge,id) in target]
            missing_ids=[id for id in mt_ids if (judge,id) not in target]
            if not matched_ids:raise ValueError(f'No measured items for {judge} {mode}')
            for id in matched_ids:
                P=probability_trace_matrix(target[judge,id]) if mode=='eight_trace_probability_mean' else np.asarray(target[judge,id]['matrices']['logit_average'])
                n=flags(P)
                b=baseline[judge,'off' if mode=='fp32' else 'on','mt',id]
                Q=np.asarray(baseline_matrices[judge,'off' if mode=='fp32' else 'on','mt',id])
                edge_flips+=int(np.sum(((P>.5)!=(Q>.5))[np.triu_indices(len(P),1)]));max_dp=max(max_dp,float(np.max(abs(P-Q))))
                d=n['no_condorcet']-b['no_condorcet'];diffs.append(d);new.append(n['no_condorcet']);old.append(b['no_condorcet'])
                flips+=int(d!=0);winner_flips+=int(n['winner']!=b['winner'])
                paired.append(dict(judge=judge,mode=mode,id=id,new=n,baseline=b,prevalence_difference=d))
            baseline_mode='off' if mode=='fp32' else 'on'
            missing_old=sum(baseline[judge,baseline_mode,'mt',id]['no_condorcet'] for id in missing_ids)
            bounds=[float((sum(diffs)-missing_old)/len(mt_ids)),float((sum(diffs)+len(missing_ids)-missing_old)/len(mt_ids))]
            baseline_ci=summaries[judge,baseline_mode,'mt']['summaries'][0]['no_condorcet_ci95']
            row=dict(judge=judge,mode=mode,items=len(diffs),expected_items=len(mt_ids),complete=not missing_ids,missing_ids=missing_ids,
                     baseline_prevalence=float(np.mean(old)),new_prevalence=float(np.mean(new)),gap=float(np.mean(diffs)),
                     full_panel_gap_bounds=bounds,new_ci95=bootstrap(new,matched_ids),baseline_full_panel_ci95=baseline_ci,
                     outside_baseline_ci95=(not baseline_ci[0]<=float(np.mean(new))<=baseline_ci[1]) if not missing_ids else None,
                     paired_ci95=bootstrap(diffs,matched_ids),paired_question_cluster_ci95=bootstrap(diffs,[i.rsplit('-',1)[0] for i in matched_ids]),flag_flips=flips,winner_flips=winner_flips,edge_sign_flips=edge_flips,max_abs_dP=max_dp)
            table.append(row)
            if mode=='eight_trace_probability_mean' and judge==judges[0]:metric_a=row['gap'] if row['complete'] else None
    robustness=[]
    for key,b in summaries.items():
        if key[2]!='mt':continue
        s=b['summaries'][0]
        robustness.append(dict(judge=key[0],mode=key[1],share_no_condorcet=s['share_no_condorcet'],ci95=s['no_condorcet_ci95'],
                               robust_002=s['robust_002_among_no_winner'],robust_005=s['robust_005_among_no_winner'],no_winner_count=s['no_winner_count']))
    vals=[x['robust_005'] for x in robustness if x['robust_005'] is not None]
    if not vals:raise RuntimeError('No defined conditional robustness shares')
    metric_b=float(np.median(vals))
    for name,value in [('precision-and-trace',table),('judge-robustness',robustness),('provenance',provenance)]:
        (out/(name+'.json')).write_text(json.dumps(value,indent=2))
    (out/'paired-flags.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in paired))
    from sim.n22.zero_events import write_reports
    write_reports(paired, out)
    import csv
    for name,rows in [('precision-and-trace',table),('judge-robustness',robustness)]:
        with (out/(name+'.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,8));ys=np.arange(len(robustness));vs=np.array([x['share_no_condorcet'] for x in robustness]);cis=np.array([x['ci95'] for x in robustness])
    ax.errorbar(vs,ys,xerr=np.maximum(0,np.array([vs-cis[:,0],cis[:,1]-vs])),fmt='o',color='#0072B2',capsize=2)
    ax.set_yticks(ys,[x['judge'].split('/')[-1]+' '+x['mode'] for x in robustness],fontsize=8);ax.set_xlabel('Share without a strict Condorcet winner (95% prompt bootstrap)');ax.set_xlim(-.02,1.02);fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'n22-judge-robustness.{ext}',dpi=180)
    metrics=dict(trace_averaged_minus_single_trace_prevalence_27b=metric_a,robust_cycle_share_edge_gt_005_median=metric_b,
                 bootstrap_panels=len(summaries),incomplete_auxiliary_panels=sum(bool(b['missing_ids']) for b in summaries.values()),precision_panels=3,trace_panels=2,undefined_robustness_cells=len(robustness)-len(vals))
    # write_result adds prediction keys; overwrite here since these are complete-panel observations.
    metrics['complete_trace_panels']=sum(x['complete'] for x in table if x['mode']=='eight_trace_probability_mean')
    metrics['missing_trace_items']=sum(len(x['missing_ids']) for x in table if x['mode']=='eight_trace_probability_mean')
    write_result(out,metrics,dict(note='Static comparison; incomplete trace rows explicitly labelled, p22a null until complete. No dynamics measured'))
    (out/'SUMMARY.md').write_text('# n22 judge-cycle robustness\n\nMeasured results: see judge-robustness.csv and precision-and-trace.csv.\n\n'+
      f'p22a: trace-minus-single prevalence {metric_a}, prediction <0: {metric_a<0 if metric_a is not None else "unscored: missing trace items"}.\n\np22b: median conditional robust-cycle share {metric_b:.8f}, prediction >=.30: {metric_b>=.30}.\n\n'+
      'No saved Inkling thinking-on panel was available. Zero no-winner denominators are undefined and counted explicitly. Prior probabilities were .65 and .50; these descriptive panels do not themselves supply a posterior over population effect signs. Bootstrap intervals express prompt-sampling uncertainty. This supersedes arm-weighted robustness readings.\n')

if __name__=='__main__':main()
