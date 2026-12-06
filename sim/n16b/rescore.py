"""Recompute p16b1 at its preregistered small-start cell unit, without simulations."""
import collections, gzip, json, os
from pathlib import Path
from google.cloud import storage
from sim.n16b import driver as d
from sim.n16b.final_read import stats, read_blob

STORE='gs://marin-us-central1/kaiyuew/research-loop/rloop-73aae347-r6572'
def main():
    out=Path(os.environ['LOOP_RUN_DIR']); out.mkdir(exist_ok=True)
    d.progress(out,0,source_run='r6572')
    client=storage.Client()
    blob=client.bucket('marin-us-central1').blob(STORE.split('/',3)[3]+'/keep/run/joined-cells.jsonl.gz')
    rows=[json.loads(s) for s in gzip.decompress(blob.download_as_bytes()).decode().splitlines()]
    small=[r for r in rows if r.get('start')=='small' and r.get('score_eligible',True)]
    assert len({(r['run'],r['matrix'],r['cell_index']) for r in small})==len(small)==153148
    score=stats(small); previous=json.loads(read_blob(STORE,'summary.json'))
    assert score==previous['recovered']
    assert score['agree']==123507 and score['unresolved']==29612 and score['resolved_disagree']==29
    assert score['strict']!=previous['recovered_median']
    assert all(r.get('resolved') for r in small if r.get('agree'))
    groups=[]
    for field in ('set','kind','judge','tau_index'):
        for value in sorted({r[field] for r in small}):
            groups.append(dict(group=field,value=value,**stats([r for r in small if r[field]==value])))
    unknown=[r for r in small if not r.get('resolved')]
    reasons=dict(collections.Counter((r.get('label') or r.get('end') or 'unspecified') for r in unknown))
    mismatches=[r for r in small if r.get('resolved') and not r.get('agree')]
    changes=[dict(stage=stage,source_run=run,old=previous[stage+'_median'],new=previous[stage]['strict'],old_unit='median of unequal arms',new_unit='eligible small-start dynamical cells',old_verdict='failed',new_verdict='failed') for stage,run in [('original','r6086'),('recovered','r6572')]]
    summary=dict(run=os.environ['LOOP_RUN_ID'],unit='eligible small-start dynamical cells',**score,unresolved_reasons=reasons,corrections=changes,source='r6572/joined-cells.jsonl.gz',original=previous['original'],patched_cells=previous['patched_cells'],recovery_runs=previous['recovery_runs'],original_resolved_cells_unchanged=True)
    d.write(out/'summary.json',summary);d.write(out/'groups.json',groups);d.write(out/'resolved-mismatches.json',mismatches)
    d.write(out/'prediction-corrections.json',dict(prediction='p16b1',threshold=.95,corrections=changes,run=os.environ['LOOP_RUN_ID'],recommended_scoring=dict(arm='n16b-final-read',metric='label_agreement',agg='median',unit='eligible small-start dynamical cells',source='one complete cell-aggregating reader; never production shard medians')))
    d.write(out/'result.json',dict(metrics={'label_agreement':score['strict'],'label_agreement_original':previous['original']['strict'],'n_small':score['n'],'n_agree':score['agree'],'n_unresolved':score['unresolved'],'resolved_mismatches':score['resolved_disagree'],'resolved_only':score['resolved_only'],'score_regression_pass':1},state={'scoring_unit':summary['unit'],'source_run':'r6572','original_resolved_cells_unchanged':True},cost=0.,tracking_url=None))
    d.progress(out,1,**score);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
