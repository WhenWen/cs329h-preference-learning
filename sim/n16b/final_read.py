"""Final original-score audit and per-cell recovery inventory; compute hosts only."""
import argparse, collections, concurrent.futures, csv, gzip, json, os, re, statistics, threading, time
from pathlib import Path
import numpy as np
from sim.n16b import driver as d

LOCAL=threading.local()
def read_blob(store, name):
    scheme, rest=store.split('://',1); bucket,prefix=rest.split('/',1)
    key=prefix+'/keep/run/'+name
    if scheme=='gs':
        if not hasattr(LOCAL,'gcs'):
            from google.cloud import storage
            LOCAL.gcs=storage.Client()
        return LOCAL.gcs.bucket(bucket).blob(key).download_as_text(timeout=120)
    if not hasattr(LOCAL,'s3'):
        import boto3
        from botocore.config import Config
        LOCAL.s3=boto3.client('s3',endpoint_url=os.getenv('CW_S3_ENDPOINT','https://cwobject.com'),region_name='US-EAST-04A',
                              aws_access_key_id=os.getenv('CW_KEY_ID'),aws_secret_access_key=os.getenv('CW_KEY_SECRET'),config=Config(s3={'addressing_style':'virtual'}))
    return LOCAL.s3.get_object(Bucket=bucket,Key=key)['Body'].read().decode()

def stats(rows):
    n=len(rows); a=sum(bool(r.get('agree')) for r in rows); u=sum(not r.get('resolved') for r in rows)
    return dict(n=n,agree=a,unresolved=u,resolved_disagree=n-a-u,strict=a/n if n else None,resolved_only=a/(n-u) if n>u else None)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--static',action='store_true'); args=ap.parse_args()
    out=Path(os.environ['LOOP_RUN_DIR']); out.mkdir(exist_ok=True); t0=time.monotonic()
    recs=json.loads((Path(__file__).parent/'final_inputs/records.json').read_text())
    sources,_,selected,matched=d.selection(); cohort=matched if args.static else selected
    source_recs=[r for r in recs if bool(r['ledger']['metrics'].get('static_only'))==args.static]
    d.progress(out,0,arms=len(source_recs))
    allcells=[]; allfixed=[]; mismatches=[]; unresolved=[]; groups=[]; audits=[]; logs=[]
    def arm(r):
        lr=r['ledger']; state=lr['state_variables']; chosen=[m for j,m in enumerate(cohort) if j%state['shards']==state['shard']]
        cells=[]; fps=[]; batches=[]; meta=[]
        for m in chosen:
            idx=m['index']; prefix=f'matrix-{idx}/'; base=dict(run=lr['id'],matrix=idx,judge=sources[idx]['judge'],prompt=sources[idx]['id'],set=m['set'])
            ff=json.loads(read_blob(r['store'],prefix+'fixed-points.json'))
            fps.extend(dict(base,**f) for f in ff)
            if args.static: continue
            rr=[json.loads(x) for x in read_blob(r['store'],prefix+'cells.jsonl').splitlines()]
            targets=[]
            for i,row in enumerate(rr):
                row=dict(base,cell_index=i,**row); cells.append(row)
                if row.get('resolved'): continue
                rate=row.get('max_real_eigenvalue'); need=row.get('required_horizon')
                if row['kind']=='flow' and need is not None and need>1e9:
                    # Negative tiny eigenvalues are NOT a qualified stability certificate.
                    row['recovery_class']='stable-slow' if row.get('theory')=='stable' else ('negative-rate-slow-sign-unresolved' if rate is not None and rate<0 else 'sign-unresolved-slow')
                elif row['kind']=='map' and row.get('budget',0)>1e9:
                    row['recovery_class']='map-iteration-horizon-over-1e9'
                else:
                    row['recovery_class']='extend'; targets.append(i)
                row['original_wall_cap']=30 if row['tau_index']<=4 else 12
                row['hit_wall_cap']=row.get('label')=='timeout' or row.get('end')=='deadline'
            # Each group has <=64 single cells, <=3 waves at 32 workers and a 180s cap.
            for j in range(0,len(targets),64): batches.append(dict(source_run=lr['id'],store=r['store'],matrix=idx,indices=targets[j:j+64],max_cell_seconds=180,workers=32))
        sm=[x for x in cells if x.get('start')=='small' and x.get('score_eligible',True)]
        st=stats(sm)
        if not args.static:
            assert st['n']==lr['metrics']['n_small'], (lr['id'],st,lr['metrics'])
            assert st['agree']==lr['metrics']['n_agree']
            assert st['unresolved']==lr['metrics']['n_unresolved']
        return cells,fps,batches,dict(run=lr['id'],arm=lr['arm'],status=lr['status'],flags=lr.get('flags'),**st)
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        futures=[ex.submit(arm,r) for r in source_recs]
        for i,f in enumerate(concurrent.futures.as_completed(futures)):
            cells,fps,batches,audit=f.result(); allcells+=cells; allfixed+=fps; groups+=batches; audits.append(audit)
            if i%20==0: d.progress(out,.8*(i+1)/len(source_recs),arms_read=i+1,arms_total=len(source_recs))
    for r in recs:
        for name,txt in r['files'].items():
            if name.endswith('.log'):
                warnings=[x for x in txt.splitlines() if re.search(r'Traceback|Error|403|AccessDenied|Assertion|FAIL|warning',x,re.I)]
                if warnings: logs.append(dict(run=r['ledger']['id'],file=name,lines=warnings))
    small=[r for r in allcells if r.get('start')=='small' and r.get('score_eligible',True)]
    summary=dict(scope='matched-static' if args.static else 'primary',arms=len(audits),status_counts=dict(collections.Counter(x['ledger']['status'] for x in source_recs)),flags=[x['ledger']['id'] for x in source_recs if x['ledger'].get('flags')],**stats(small))
    if not args.static: summary['median_arm_strict']=statistics.median(x['strict'] for x in audits)
    summary['fixed_rows']=len(allfixed);summary['fixed_failures']=sum(not x.get('ok') for x in allfixed)
    summary['borda_bt_rank_failures']=sum(not x.get('borda_rank_agrees_bt') for x in allfixed)
    summary['recovery_groups']=len(groups)
    summary['recovery_cells']=sum(len(g['indices']) for g in groups)
    summary['unresolved_classes_small']=dict(collections.Counter(r.get('recovery_class') for r in small if not r.get('resolved')))
    summary['wall_capped_small']=sum(r.get('hit_wall_cap',False) for r in small)
    unstable=[r for r in small if r.get('theory')=='unstable' and r['kind']=='flow']
    summary['tau_critical']=max((r['tau'] for r in unstable),default=None)
    group_rows=[]
    for field in ('set','judge','tau_index','kind'):
        for value in sorted({r[field] for r in small}): group_rows.append(dict(group=field,value=value,**stats([r for r in small if r[field]==value])))
    static=[]
    for view in ('logit_average','first','reverse'):
        for category in ('a','b','c','other'):
            for algo in ('ipo','dpo'):
                for ti in range(13):
                    rr=[r for r in allfixed if r['view']==view and r['set']==category and r['algo']==algo and r['tau_index']==ti and r['lam']==1]
                    if not rr: continue
                    ok=[r for r in rr if r.get('ok')]
                    static.append(dict(view=view,set=category,algo=algo,tau_index=ti,n=len(rr),resolved=len(ok),winner_changes=sum(r['top_disjoint_borda'] for r in ok),
                                       winner_change_share_strict=sum(r['top_disjoint_borda'] for r in ok)/len(rr),
                                       median_l1_nash=statistics.median(r['l1_nash_set'] for r in ok) if ok else None,
                                       median_l1_offpolicy=statistics.median(r['l1_offpolicy_bt'] for r in ok) if ok else None))
    summary['small_tau_set_b']=[r for r in static if r['view']=='logit_average' and r['set']=='b' and r['tau_index']==0]
    summary['by_kind']=[r for r in group_rows if r['group']=='kind']
    # Maintain original cells verbatim plus provenance; raw archive is compressed under keep/run.
    for name,rows in [('cells.jsonl.gz',allcells),('fixed.jsonl.gz',allfixed)]:
        with gzip.open(out/name,'wt') as f:
            for row in rows: f.write(json.dumps(d.clean(row),allow_nan=False)+'\n')
    for name,obj in [('summary.json',summary),('groups.json',group_rows),('static-summary.json',static),('arm-audit.json',audits),('recovery-manifest.json',groups),('log-findings.json',logs),('resolved-mismatches.json',[r for r in small if r.get('resolved') and not r.get('agree')])]: d.write(out/name,obj)
    # Compact per-shard inventory records every unresolved cell and its required horizon.
    with gzip.open(out/'unresolved-inventory.jsonl.gz','wt') as f:
        for r in allcells:
            if not r.get('resolved'): f.write(json.dumps(d.clean(r))+'\n')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(10,3.6))
    ts=[r for r in group_rows if r['group']=='tau_index']
    if ts:
        axs[0].plot([d.TAUS[r['value']] for r in ts],[r['strict'] for r in ts],'o-',label='Strict')
        axs[0].plot([d.TAUS[r['value']] for r in ts],[r['resolved_only'] for r in ts],'s--',label='Resolved only')
        axs[0].axhline(.95,c='gray',ls=':');axs[0].set(xscale='log',xlabel='KL strength tau',ylabel='Dynamical agreement',ylim=(0,1.03));axs[0].legend()
    for algo in ('ipo','dpo'):
        rr=[r for r in static if r['view']=='logit_average' and r['set']=='b' and r['algo']==algo]
        if rr: axs[1].plot([d.TAUS[r['tau_index']] for r in rr],[r['winner_change_share_strict'] for r in rr],label=algo.upper())
    axs[1].set(xscale='log',xlabel='KL strength tau',ylabel='Set b: winner differs from Borda',ylim=(0,1.03));axs[1].legend();fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/('final-original.'+ext),dpi=180)
    d.write(out/'result.json',dict(metrics={'label_agreement':summary.get('strict'),'read_arms':len(audits),'fixed_failures':summary['fixed_failures']},state={'scope':summary['scope'],'recovery_pending':True,'wall_seconds':time.monotonic()-t0},cost=0.,tracking_url=None))
    d.progress(out,1,**summary); print(json.dumps(d.clean(summary)),flush=True)
if __name__=='__main__':main()
