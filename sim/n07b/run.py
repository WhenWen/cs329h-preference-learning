"""Online four-batch comparisons with exact historical replay and long tails."""
import argparse
import csv
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import numpy as np
import wandb
from google.cloud import storage
from scipy.special import softmax
from sim.block07.model import linearization, step_matrix, tail_stats, quantities
from sim.block07.run import Store
from sim.n07b.legacy_model import equilibrium as legacy_equilibrium
from sim.n07b.kernel import initialize, advance, rng_get, rng_set
from sim.n07b.analysis import batch_fit, decay_fit, growth_fit
from sim.n07b.table import comparison_rows

BATCHES=(256,1024,4096,16384)

def read_manifest(uri,digest):
    if uri.startswith('gs://'):
        bucket,_,key=uri[5:].partition('/')
        raw=storage.Client().bucket(bucket).blob(key).download_as_bytes()
    else:raw=Path(uri).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==digest,'manifest digest changed'
    return json.loads(raw)

def save_json(store,path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,allow_nan=False));temp.replace(path)
    store.put(path)

def parameters(entry):
    p=entry['parameters'];P=np.array(entry['P']);r=np.array(entry['rstar']);x=np.array(entry['xstar'])
    J,Q,H,K=linearization(P,p['tau'],p['lam'],p['alpha'] or 1.,p['algorithm'],r,x)
    F=step_matrix(J,H,K,p['tau'],p['alpha'] or 1.,p['actual_b'],p['algorithm'])
    values,left=np.linalg.eig(F.T.astype(complex));rates=np.log(values)/p['actual_b']
    index=int(np.argmax(rates.real));mode=left[:,index];mode/=np.linalg.norm(mode)
    return P,r,x,Q,mode,rates[index]

def simulate_batch(entry,B,out,smoke=False):
    store=Store(out);cid=entry['cell_id'];p=entry['parameters'];h=p['actual_b']
    result_rel=Path('shared/results/07b')/f'{os.environ["LOOP_RUN_ID"]}-{cid}-B{B}.json'
    result_path=store.restore(result_rel)
    if result_path.exists():return json.loads(result_path.read_text())
    P,rstar,xstar,Q,mode,rate=parameters(entry)
    observations=[o for o in entry['observations'] if o['B']==B]
    assert len(observations)<=1, 'duplicate batch observation after canonical grid join'
    # Preserve the original host's one-ULP alpha/step values for exact replay.
    if observations:
        p={**p,'alpha':observations[0]['alpha'],'actual_b':observations[0]['actual_b']}
        h=p['actual_b']
    # Reproduce the original root and start exactly where it was valid.
    # Invalid weight-2 F3 starts are explicitly replaced, never called replay.
    repaired=entry['root_repair_required'] and p['algorithm']!='ipo'
    r0,x0=(rstar,xstar) if repaired else legacy_equilibrium(P,p['tau'],p['lam'],p['algorithm'])
    direction=np.random.default_rng(0).normal(size=len(P));direction-=direction.mean();direction/=np.linalg.norm(direction)
    oldsteps=max([o['steps'] for o in observations if not repaired] or
                 [int(np.ceil(min(1e6,max(100.,30/max(abs(rate.real),1e-12)))/h))])
    oldfirst=int(.8*oldsteps);oldstride=max(1,int(np.ceil((oldsteps-oldfirst)/2000)))
    tail_time=min(1e6,max(500.,60/max(abs(rate.real),1e-12)))
    tailsteps=int(np.ceil(tail_time/h));ideal_dt=min(1.,.1/max(abs(rate.real),abs(rate.imag),1e-3))
    stride=max(1,int(ideal_dt/h),int(np.ceil(tailsteps/262144)))
    if smoke:oldsteps=1000;oldfirst=800;oldstride=1;tailsteps=2000;stride=1
    endsteps=oldsteps+tailsteps
    ck_rel=Path('keep/n07b')/cid/f'B{B}.npz';ck=store.restore(ck_rel)
    phase='replay';step=0;parts=[];state_parts=[];replay={};status=0
    rr,xx=initialize(r0+p['start']*direction,x0+p['start']*direction,0)
    if ck.exists():
        with np.load(ck,allow_pickle=False) as z:
            meta=json.loads(str(z['meta']));phase=meta['phase'];step=meta['step'];replay=meta['replay'];status=meta.get('status',0)
            rr=z['r'];xx=z['x'];parts=[z['tail']];state_parts=[z['states']];rng_set(meta['rng'])
    all_tail=np.concatenate(parts) if parts else np.empty((0,len(P)))
    all_states=np.concatenate(state_parts) if state_parts else np.empty((0,2*len(P)))
    t0=time.monotonic()
    while step<endsteps and not status:
        boundary=oldsteps if phase=='replay' else endsteps
        stop=min(boundary,step+1000000)
        first=oldfirst if phase=='replay' else oldsteps
        skip=oldstride if phase=='replay' else stride
        rr,xx,tail,states,status=advance(P,p['tau'],p['lam'],p['alpha'] or 1.,B,p['algorithm'],h,rr,xx,step,stop,first,skip)
        parts.append(tail)
        if phase=='tail':state_parts.append(states)
        step=stop
        if phase=='replay' and (step==oldsteps or status):
            saved=np.concatenate(parts) if parts else np.empty((0,len(P)))
            replay={'status':int(status),'required':bool(observations) and not repaired and not smoke,
                    'reason':'repaired invalid F3 start' if repaired else ('smoke' if smoke else 'original root and stream'),
                    'compared_observations':[],'passed':True}
            if replay['required']:
                for old in observations:
                    comp={'source_run':old['run_id'],'status_matches':int(status)==old['undefined_fit_status']}
                    error=0.
                    if len(saved) and old.get('tail_policy'):
                        sparse=saved[::max(1,len(saved)//100)]
                        error=float(np.max(abs(sparse-np.array(old['tail_policy'])))) if sparse.shape==np.array(old['tail_policy']).shape else 1.
                        # Replay amplitudes are independent of the root-distance score.
                        amp=tail_stats(saved,np.array(old['fixed_point']))['oscillation_amplitude']
                        comp['amplitude_error']=abs(amp-old['oscillation_amplitude'])
                    comp['tail_max_error']=error
                    comp['passed']=comp['status_matches'] and error<1e-9 and comp.get('amplitude_error',0.)<1e-9
                    replay['passed'] &= comp['passed'];replay['compared_observations'].append(comp)
            parts=[];state_parts=[];phase='tail'
        all_tail=np.concatenate(parts) if parts else np.empty((0,len(P)))
        all_states=np.concatenate(state_parts) if state_parts else np.empty((0,2*len(P)))
        meta={'phase':phase,'step':step,'rng':rng_get(),'replay':replay,'status':int(status)}
        ck.parent.mkdir(parents=True,exist_ok=True)
        tmp=ck.with_suffix('.tmp.npz');np.savez_compressed(tmp,r=rr,x=xx,tail=all_tail,states=all_states,meta=json.dumps(meta));tmp.replace(ck);store.put(ck)
        parts=[all_tail];state_parts=[all_states]
        # Parent polls these lightweight counters and sends them online.
        progress=out/'worker_progress'/f'{cid}-B{B}.json';progress.parent.mkdir(parents=True,exist_ok=True)
        temporary=progress.with_suffix('.tmp');temporary.write_text(json.dumps({'steps':step,'total':endsteps,'phase':phase}));temporary.replace(progress)
        if status:break
    row={'cell_id':cid,'B':B,'seed':0,'parameters':p,'role':entry['role'],'replay':replay,
         'root_repair_required':repaired,'undefined_fit_status':int(status),'completed':status==0,
         'burn_steps':oldsteps,'tail_steps':tailsteps,'record_stride':stride,'tail_dt':stride*h,
         'tail_efolds':tailsteps*h*abs(float(rate.real)),
         'undersampled':bool(stride*h>2*ideal_dt),'max_real_eigenvalue':float(rate.real),
         'flow_max_real_eigenvalue':entry['flow_max_real_eigenvalue'],
         'seconds_this_attempt':time.monotonic()-t0,'scope':'smoke' if smoke else 'production'}
    if len(all_tail)>=100 and status==0:
        centered=all_states-np.r_[rstar,xstar]
        z=(np.column_stack([centered[:,:len(P)]@Q,centered[:,len(P):]@Q]) if p['algorithm']=='reward' else centered[:,len(P):]@Q)@mode
        row.update(tail_stats(all_tail,softmax(xstar)))
        row.update(decay_fit(z,stride*h));row.update(growth_fit(z,stride*h))
        row['decay_ratio']=row['decay_rate']/abs(float(rate.real)) if row['decay_rate'] is not None and rate.real!=0 else None
        gaps=np.array([quantities(P,q,p['tau'])[:2] for q in all_tail[::max(1,len(all_tail)//4000)]])
        row.update(exploitability_E0=float(gaps[:,0].mean()),regularized_gap_Etau=float(gaps[:,1].mean()),
                   cyclic_share_kappa=quantities(P,all_tail.mean(0),p['tau'])[2],mean_policy=all_tail.mean(0).tolist(),
                   amplitude_windows=[tail_stats(s,softmax(xstar))['oscillation_amplitude'] for s in np.array_split(all_tail,8)],
                   tail_policy=all_tail[::max(1,len(all_tail)//1000)].tolist())
    else:
        row.update(oscillation_amplitude=None,decay_rate=None,decay_ratio=None,
                   exploitability_E0=None,regularized_gap_Etau=None,cyclic_share_kappa=quantities(P,softmax(xstar),p['tau'])[2])
    save_json(store,result_path,row)
    return row

def compare_cell(entry,outstr,smoke):
    out=Path(outstr);rows=[simulate_batch(entry,B,out,smoke) for B in BATCHES]
    good=all(r['completed'] and r.get('oscillation_amplitude') is not None for r in rows)
    fit=batch_fit(BATCHES,[r['oscillation_amplitude'] for r in rows]) if good else {'noise_law_slope':None,'slope_r2':None}
    slope=fit['noise_law_slope'];ratios=[r['decay_ratio'] for r in rows if r.get('decay_ratio') is not None]
    decay_ok=len(ratios)==4 and all(.5<=r<=2 for r in ratios) and all(r.get('decay_r2',0)>=.8 for r in rows)
    resolved=good and all(r['tail_efolds']>=30 and not r['undersampled'] and r['replay'].get('passed') for r in rows)
    label='unresolved'
    if resolved and slope is not None:
        if -.65<=slope<=-.35 and decay_ok:label='stable quasi-cycle'
        elif slope>-.15:label='nonvanishing oscillation'
    predicted_stable=entry['max_real_eigenvalue']<0
    agreement=None if label=='unresolved' else float((label=='stable quasi-cycle')==predicted_stable)
    result={'cell_id':entry['cell_id'],'parameters':entry['parameters'],'role':entry['role'],**fit,
            'label':label,'label_agreement':agreement,'predicted_stable':predicted_stable,
            'max_real_eigenvalue':entry['max_real_eigenvalue'],'decay_match':decay_ok,
            'decay_ratio_median':float(np.median(ratios)) if ratios else None,
            'batches':rows,'replay_passed':all(r['replay'].get('passed',False) for r in rows)}
    store=Store(out);path=out/'shared/results/07b'/f'{os.environ["LOOP_RUN_ID"]}-{entry["cell_id"]}-comparison.json'
    save_json(store,path,result);return result

def finite_mean(values):
    xs=[v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(xs)) if xs else None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--sha256',required=True)
    ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=1)
    ap.add_argument('--workers',type=int,default=8);ap.add_argument('--cell-id');ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--exclude-cell-id',action='append',default=[])
    args=ap.parse_args();out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True);store=Store(out)
    manifest=read_manifest(args.manifest,args.sha256)
    entries=[e for i,e in enumerate(manifest['cells']) if (e['cell_id']==args.cell_id if args.cell_id else i%args.shards==args.shard)
             and e['cell_id'] not in args.exclude_cell_id]
    if not entries:raise RuntimeError('empty experiment selection')
    run=wandb.init(project='cs329h-cycles',id=os.environ['LOOP_RUN_ID'].replace('-','_'),name=os.environ['LOOP_RUN_ID'],
                   mode='online',resume='allow',config={**vars(args),'seed':0,'batches':BATCHES})
    if run.settings.mode!='online' or not run.url:raise RuntimeError('online W&B required before sampling')
    t0=time.monotonic();results=[]
    # Historical logs are provenance only and explicitly disclosed as offline at the time.
    old_ids=sorted({o['run_id'] for e in entries for o in e['observations']})
    histories=json.loads(Path('sim/n07b/old_histories.json').read_text())
    provenance={'deviation':'Original n07 sampling had no online W&B. These histories are uploaded retrospectively; new sampling is online.',
                'histories':{k:histories.get(k) for k in old_ids},'manifest_sha256':args.sha256}
    prov=out/'shared/results/07b'/f'{os.environ["LOOP_RUN_ID"]}-provenance.json';save_json(store,prov,provenance)
    artifact=wandb.Artifact('n07b-provenance-'+os.environ['LOOP_RUN_ID'],type='provenance');artifact.add_file(str(prov));run.log_artifact(artifact)
    # Compile before fork; no sampling is needed for compilation.
    e=entries[0];p=e['parameters'];P=np.array(e['P']);r=np.array(e['rstar']);x=np.array(e['xstar'])
    initialize(r,x,0)
    advance(P,p['tau'],p['lam'],p['alpha'] or 1.,256,p['algorithm'],p['actual_b'],r,x,0,0,0,1)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs={pool.submit(simulate_batch,e,B,out,args.smoke):e['cell_id'] for e in entries for B in BATCHES}
        pending=set(jobs);finished={e['cell_id']:0 for e in entries};byid={e['cell_id']:e for e in entries}
        while pending:
            done,pending=wait(pending,timeout=20,return_when=FIRST_COMPLETED)
            for f in done:
                f.result();cid=jobs[f];finished[cid]+=1
                if finished[cid]==len(BATCHES):
                    # All four results are now local; compare_cell only reads them.
                    results.append(compare_cell(byid[cid],str(out),args.smoke))
            progress_files=list((out/'worker_progress').glob('*.json')) if (out/'worker_progress').exists() else []
            progress=[json.loads(p.read_text()) for p in progress_files]
            metrics={'finished_cells':len(results),'total_cells':len(entries),
                     'recorded_steps':sum(p['steps'] for p in progress)}
            fraction=len(results)/len(entries)
            with (out/'progress.jsonl').open('a') as f:f.write(json.dumps({'fraction':fraction,'metrics':metrics})+'\n')
            run.log(metrics)
    table=[]
    for result in results:
        table.extend(comparison_rows(result))
    path=out/'shared/results/07b'/f'{os.environ["LOOP_RUN_ID"]}-cells.csv'
    fields=sorted(set().union(*(r.keys() for r in table)))
    with path.open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(table)
    store.put(path);run.log({'cells':wandb.Table(columns=fields,data=[[r.get(k) for k in fields] for r in table])})
    disagreement=[r for r in results if r['role']=='disagreement']
    primary=[r for r in disagreement if r['parameters']['start']==.001 and not r['parameters']['fixed_b_sensitivity']]
    slopes=[r['noise_law_slope'] for r in disagreement if r['noise_law_slope'] is not None]
    metrics={'noise_law_slope':float(np.median(slopes)) if slopes else None,
             'all_cell_noise_law_slope':finite_mean([r['noise_law_slope'] for r in results]),
             'label_agreement':finite_mean([r['label_agreement'] for r in primary]),
             'label_agreement_all_resolved':finite_mean([r['label_agreement'] for r in results]),
             'cells':len(results),'disagreement_cells':len(disagreement),
             'unresolved_cells':sum(r['label']=='unresolved' for r in results),
             'replay_failures':sum(not r['replay_passed'] for r in results)}
    state={k:finite_mean([b.get(k) for r in results for b in r['batches']]) for k in
           ('exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa')}
    state.update(scope='smoke' if args.smoke else 'production',manifest_uri=args.manifest,manifest_sha256=args.sha256,
                 cpu_chip_hours=(time.monotonic()-t0)/3600*max(1,args.workers/8),
                 artifact_prefix=os.environ.get('LOOP_GCS_DIR'),
                 edge_method='bracket alpha where radial amplitude growth changes sign; combine all shards before claiming shifted edges',
                 unresolved_policy='retain unresolved; never score covariance-adjusted labels as primary evidence')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(9,3.5))
    for r in results:
        valid=[b for b in r['batches'] if b.get('oscillation_amplitude')]
        axs[0].loglog([b['B'] for b in valid],[b['oscillation_amplitude'] for b in valid],alpha=.5)
        for b in valid:
            if b.get('decay_rate') and b['max_real_eigenvalue']<0:
                axs[1].loglog(abs(b['max_real_eigenvalue']),b['decay_rate'],'o',alpha=.5)
    axs[0].set(xlabel='Batch size B',ylabel='Tail policy RMS amplitude')
    axs[1].set(xlabel='Predicted decay rate (policy time)',ylabel='Measured autocorrelation decay rate')
    axs[1].plot([1e-5,10],[1e-5,10],color='black',lw=.7);fig.tight_layout()
    figdir=out/'shared/figures';figdir.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf'):
        f=figdir/f'n07b-{os.environ["LOOP_RUN_ID"]}.{ext}';fig.savefig(f,dpi=180);store.put(f)
    plt.close(fig)
    run.log(metrics);tracking=run.url;run.finish()
    result={'metrics':metrics,'state':state,'cost':0.,'tracking_url':tracking}
    save_json(store,out/'result.json',result);print(json.dumps(result),flush=True)
    if metrics['replay_failures']:raise RuntimeError('historical replay failed; inspect saved comparisons before using science')

if __name__=='__main__':main()
