"""Final node review: audit every local-record snapshot and normalize q0041."""
import collections,json,math,os
from pathlib import Path
import numpy as np
import fsspec
from sim.n16.check import tests


def main():
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True,parents=True)
    def progress(f,m):
        with (out/'progress.jsonl').open('a') as h:h.write(json.dumps({'fraction':f,'metrics':m})+'\n')
    progress(0,{})
    tests()
    snap=json.loads(Path('sim/n16/review_snapshot.json').read_text());arms=snap['arms'];by_id={r['ledger']['id']:r for r in arms}
    node=[r for r in arms if r['ledger']['node']=='n16'];sources=[by_id[r] for r in snap['source_runs']]
    assert len(node)==1011 and len(sources)==1011
    invalid=[];resets=[];source_warnings=[];missing=[];off_controls=[];mismatches=[]
    def finite(x):
        if isinstance(x,float):return math.isfinite(x)
        if isinstance(x,dict):return all(finite(v) for v in x.values())
        if isinstance(x,list):return all(finite(v) for v in x)
        return True
    for r in arms:
        run=r['ledger']['id']
        if r['missing']:missing.append({'run':run,'files':r['missing'],'status':r['ledger']['status']})
        if not finite(r.get('result')) or not finite(r.get('progress')):invalid.append(run)
        fractions=[p['fraction'] for p in r.get('progress',[]) if p['fraction'] is not None]
        if any(b<a for a,b in zip(fractions,fractions[1:])):resets.append(run)
        exp=r['ledger'].get('expected')
        if exp and r.get('result'):
            actual=r['result']['metrics'].get(exp['metric'])
            if actual is None or abs(actual-exp['value'])>exp['tolerance']:off_controls.append(run)
        if r.get('result'):
            for key in ['share_no_condorcet','share_no_condorcet_single_order']:
                if r['result']['metrics'].get(key)!=r['ledger']['metrics'].get(key):mismatches.append((run,key))
    for r in sources:
        run=r['ledger']['id'];assert r['ledger']['status']=='done' and not r['ledger']['flags'],run
        assert r['result']['metrics']['control_correct_probability']>.5,run
        if r.get('log_errors'):source_warnings.append({'run':run,'errors':r['log_errors']})
    assert not invalid and not off_controls and not mismatches,(invalid,off_controls,mismatches)
    # Preserve historical raw records; normalize every reader-facing alias.
    removed=0
    def clean(x):
        nonlocal removed
        if isinstance(x,dict):
            if 'label_agreement' in x:
                if 'human_majority_agreement' in x:assert x['label_agreement']==x['human_majority_agreement']
                removed+=1
            return {k:clean(v) for k,v in x.items() if k!='label_agreement'}
        if isinstance(x,list):return [clean(v) for v in x]
        return x
    fs,prefix=fsspec.core.url_to_fs('gs://marin-us-central1/kaiyuew/research-loop/rloop-73aae347-r6032/keep/run')
    with fs.open(prefix+'/corrected_report.json') as h:report=clean(json.load(h))
    report['scope']='Five CPU judges; full eight-judge median predictions established by missing-data bounds; larger judges remain unmeasured.'
    rows=[r for r in report['summary'] if r['dataset']=='all']
    raw_aggregation={}
    for key in ['share_no_condorcet','share_no_condorcet_single_order']:
        values=[r['result']['metrics'][key] for r in node if r.get('result') and r['ledger']['status']=='done' and r['result']['metrics'].get(key) is not None]
        raw_aggregation[key]={'raw_shard_median':float(np.median(values)),'raw_shards':len(values),
                              'observed_five_judge_median_lower':float(np.median([r[key] for r in rows])),
                              **report['eight_judge_prediction_bounds'][key]}
    for score in snap['raw_prediction_scores']:
        assert raw_aggregation[score['metric']]['raw_shard_median']==score['measured']
    audit={'snapshot_utc':snap['utc'],'node_arm_count':len(node),'node_statuses':dict(collections.Counter(r['ledger']['status'] for r in node)),
           'node_failures':[r['ledger']['id'] for r in node if r['ledger']['status']=='failed'],
           'node_flags':[r['ledger']['id'] for r in node if r['ledger']['flags']],
           'all_reviewed_arms':len(arms),'result_files':sum('result' in r for r in arms),'progress_files':sum('progress' in r for r in arms),'log_files':sum('log_bytes' in r for r in arms),
           'progress_rows':sum(len(r.get('progress',[])) for r in arms),'missing_files':missing,'nonfinite':invalid,'fraction_resets':resets,'off_controls':off_controls,'result_ledger_mismatches':mismatches,'source_log_errors':source_warnings,
           'source_count':len(sources),'all_source_factual_controls_pass':True,'raw_aggregation':raw_aggregation,'raw_prediction_scores':snap['raw_prediction_scores']}
    report['final_review']=audit
    (out/'normalized_arm_records.json').write_text(json.dumps(clean(snap),separators=(',',':')))
    audit['removed_legacy_aliases']=removed
    (out/'review_report.json').write_text(json.dumps(report,indent=2))
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    progress(.8,{'source_controls_passed':len(sources)})
    for ext in ['png','pdf']:
        with fs.open(prefix+'/n16-certified-cpu.'+ext) as h:(out/('n16-certified-cpu.'+ext)).write_bytes(h.read())
    result={'metrics':{'review_control_pass':1,'reviewed_node_arms':len(node),'reviewed_source_arms':len(sources),'cells':report['audit']['cells'],
                       'share_no_condorcet':None,'share_no_condorcet_single_order':None,
                       'p16a_eight_judge_median_lower_bound':raw_aggregation['share_no_condorcet']['median_lower'],
                       'p16b_eight_judge_median_lower_bound':raw_aggregation['share_no_condorcet_single_order']['median_lower']},
            'state':{'scope':report['scope'],'exploitability_E0':None,'regularized_gap_Etau':None,'max_real_eigenvalue':None,'oscillation_amplitude':None,'cyclic_share_kappa':None,'metric_rule':'q0041; human agreement is never a theorem-label score'},'cost':0,'tracking_url':None}
    (out/'result.json').write_text(json.dumps(result));progress(1,result['metrics']);print(json.dumps(audit))
if __name__=='__main__':main()
