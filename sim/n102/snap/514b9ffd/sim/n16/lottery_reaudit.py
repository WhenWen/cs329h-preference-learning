"""Parallel reanalysis of stored R5 matrices; never load a language model."""
import argparse, concurrent.futures, json, os, time
from pathlib import Path
import numpy as np
from sim.n16.analysis import matrix_stats


def audit_source(source):
    import fsspec
    fs,prefix=fsspec.core.url_to_fs(source['store'])
    with fs.open(prefix+'/result.json') as f:result=json.load(f)
    assert result['state']['manifest_sha256']==source['manifest_sha256']
    with fs.open(prefix+'/keep/run/matrices.jsonl') as f:lines=f.read().decode().splitlines()
    assert lines
    records=[];changes=[]
    for line in lines:
        record=json.loads(line);record['judge']=result['state']['judge'];record['source_run']=source['run']
        before=record['stats'];after={}
        for order,P in record['matrices'].items():
            old=before[order]
            try:new=matrix_stats(P,record.get('logit_matrices',{}).get(order))
            except Exception as e:raise RuntimeError({'source':source['run'],'id':record['id'],'order':order,'P':P}) from e
            after[order]=new
            for key in ['cyclic_share_kappa','no_condorcet','no_weak_condorcet','intransitive_triads','exploitability_E0','regularized_gap_Etau']:
                assert abs(old[key]-new[key])<1e-12,(source['run'],record['id'],order,key)
            changes.append({'source_run':source['run'],'judge':record['judge'],'id':record['id'],'order':order,
                            'support_before':old['maximal_support_union'],'support_after':new['maximal_support_union'],
                            'support_changed':old['maximal_support_union']!=new['maximal_support_union'],
                            'borda_outside_before':old['borda_outside_support'],'borda_outside_after':new['borda_outside_support'],
                            'max_lottery_difference':float(np.max(abs(np.array(old['maximal_lottery'])-new['maximal_lottery']))),
                            'l1_selected_difference':abs(old['l1_borda_maximal_lottery']-new['l1_borda_maximal_lottery']),
                            'l1_set_difference':abs(old['l1_borda_equilibrium_set']-new['l1_borda_equilibrium_set']),
                            'certificate':new['lottery_certificate']})
        record['stats']=after;record['lottery_solver_revision']='exact-rational-v2';records.append(record)
    return records,changes


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int,required=True);ap.add_argument('--workers',type=int,default=8);a=ap.parse_args()
    manifest=json.loads(Path('sim/n16/lottery_reaudit_sources.json').read_text());sources=manifest['shards'][a.shard];assert sources
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True,parents=True);start=time.time();all_changes=[];cells=0
    def progress(f,m):
        with (out/'progress.jsonl').open('a') as h:h.write(json.dumps({'fraction':f,'metrics':m})+'\n')
    (out/'corrected_matrices.jsonl').write_text('')
    progress(0,{'sources':len(sources)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(audit_source,s):s for s in sources}
        for done,f in enumerate(concurrent.futures.as_completed(futures),1):
            records,changes=f.result();all_changes.extend(changes);cells+=len(records)
            with (out/'corrected_matrices.jsonl').open('a') as h:
                for r in records:h.write(json.dumps(r)+'\n')
            progress(done/len(sources),{'sources_done':done,'corrected_cells':cells})
    (out/'lottery_changes.json').write_text(json.dumps(all_changes))
    metrics={'sources':len(sources),'corrected_cells':cells,'matrices':len(all_changes),
             'support_changes':sum(c['support_changed'] for c in all_changes),
             'borda_outside_changes':sum(c['borda_outside_before']!=c['borda_outside_after'] for c in all_changes),
             'max_lottery_difference':max(c['max_lottery_difference'] for c in all_changes),
             'max_l1_set_difference':max(c['l1_set_difference'] for c in all_changes),
             'share_no_condorcet':None,'share_no_condorcet_single_order':None}
    result={'metrics':metrics,'state':{'solver':'exact-rational-v2','shard':a.shard,'source_runs':[s['run'] for s in sources],'snapshot':manifest['snapshot'],'wall_seconds':time.time()-start,'scope':'LP-derived statistics only, raw preferences and non-LP statistics verified unchanged'},'cost':0,'tracking_url':None}
    (out/'result.json').write_text(json.dumps(result));print(json.dumps(result))
if __name__=='__main__':main()
