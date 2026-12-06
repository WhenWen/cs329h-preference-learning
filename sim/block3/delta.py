"""C4 extensions of immutable completed starts, and common artifact utilities."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path
import signal
import time
import numpy as np
import pandas as pd
from experiment import simulate, storage

SOURCE_PREFIX='kaiyuew/research-loop/rloop-73aae347-'

def weighted_hodge(Y,p):
    Y,p=np.asarray(Y),np.asarray(p)
    s=Y@p
    residual=Y-s[:,None]+s[None,:]
    w=p[:,None]*p[None,:]
    total=np.sum(w*Y**2)
    return float(np.sum(w*residual**2)/total) if total>0 else 0.

def source_data(run,done=True):
    from google.cloud import storage as gcs
    b=gcs.Client().bucket('marin-us-central1')
    prefix=SOURCE_PREFIX+run+'/shared/results/block3/'
    mats=json.loads(b.blob(prefix+f'matrices_{run}.json').download_as_text())
    if done:
        df=pd.read_csv(io.StringIO(b.blob(prefix+f'cells_{run}.csv').download_as_text()))
    else:
        ck=json.loads(b.blob(prefix+'checkpoint.json').download_as_text())
        df=pd.DataFrame([r for v in ck.values() for r in v['rows']])
    return mats,df

def identity(r):
    return int(r['draw']),float(r['lam']),round(float(r['alpha']),10),float(r['start_size'])

class Writer:
    def __init__(self):
        self.run=os.environ['LOOP_RUN_ID'];self.out=Path(os.environ['LOOP_RUN_DIR'])
        self.raw=self.out/'shared/results/block3'; self.raw.mkdir(parents=True,exist_ok=True)
        self.bucket,self.prefix=storage();self.start=time.monotonic()
    def save(self,name,obj):
        dest=self.raw/name
        if isinstance(obj,pd.DataFrame): obj.to_csv(dest,index=False)
        else: dest.write_text(json.dumps(obj,allow_nan=False))
        self.upload(dest);return dest
    def upload(self,path):
        if self.bucket is not None:
            self.bucket.blob(self.prefix+'/'+str(path.relative_to(self.out))).upload_from_filename(str(path))
    def progress(self,fraction,metrics):
        rec=json.dumps({'fraction':fraction,'metrics':metrics})
        with (self.out/'progress.jsonl').open('a') as f:f.write(rec+'\n')
        print(rec,flush=True)
    def finish(self,metrics,state):
        result={'metrics':metrics,'state':state,'cost':0,'cpu_chip_hours':(time.monotonic()-self.start)/3600,
                'tracking_url':None,'artifact_prefix':os.environ.get('LOOP_GCS_DIR'),
                'artifact_files':[str(p.relative_to(self.out)) for p in self.raw.iterdir()]}
        path=self.out/'result.json';path.write_text(json.dumps(result,allow_nan=False));self.upload(path)
        self.progress(1,metrics)

def extend_one(task):
    original=task.pop('original')
    def timeout(signum,frame): raise TimeoutError('120-second trajectory wall budget')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(120)
    failure=None
    try:
        try: answer=simulate(task)
        except RuntimeError:
            task['method']='Radau';answer=simulate(task)
        row=answer['rows'][0]
        row['extension_status']='completed'
    except (TimeoutError,RuntimeError,ValueError,FloatingPointError) as e:
        failure=str(e)
        row=dict(original)
        row.update(label='unresolved',agreement_lower=0,agreement_upper=1,
                   agreement_c5=0,
                   extension_status='budget_censored' if isinstance(e,TimeoutError) else 'solver_failure',
                   extension_error=failure,requested_horizon=task['horizon_override'])
        answer={'rows':[row],'traces':[],'key':task['key']}
    finally:signal.alarm(0)
    row.update(source_run=task['source_run'],source_horizon=original['horizon'],
               source_label=original['label'],source_agreement_lower=original['agreement_lower'],
               replay_from_initial_condition=True)
    # CSV missing values are encoded as null in durable JSON.
    answer=json.loads(json.dumps(answer,default=float))
    def clean(x):
        if isinstance(x,float) and not np.isfinite(x):return None
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
        if isinstance(x,list):return [clean(v) for v in x]
        return x
    return clean(answer)

def extension(index):
    w=Writer();w.progress(0,{})
    spec=json.loads(Path('sim/block3/delta_shards.json').read_text())[index]
    run=spec['source'];mats,df=source_data(run,spec['source_done'])
    lookup={identity(r):r for r in df.to_dict('records')}
    matrices={m['draw']:m for m in mats['matrices']}
    tasks=[]
    for id0 in spec['ids']:
        ident=(int(id0[0]),float(id0[1]),round(float(id0[2]),10),float(id0[3]))
        old=lookup[ident]
        assert old['label']=='unresolved' or old['slow']
        mat=matrices[ident[0]];root=next(r for r in mat['roots'] if r['lambda']==ident[1])
        horizon=min(1e9,max(10*old['horizon'],min(1e9,old['horizon_required'])))
        assert horizon>old['horizon']
        task={k:old[k] for k in ['kind','kappa_target','cyclic_share_kappa','strength','draw','tau','lam','alpha','fixed_point_residual','t4b_ratio']}
        if pd.isna(task['kappa_target']):task['kappa_target']=None
        if pd.isna(task['t4b_ratio']):task['t4b_ratio']=None
        task.update(P=mat['P'],r=root['r'],key=f'{run}:{ident}',starts=[ident[3]],horizon_override=horizon,
                    horizon_cap=1e9,source_run=run,original=old,record_growth=True)
        tasks.append(task)
    assert tasks,'No data is not a result'
    done={};checkpoint=w.raw/f'extension_checkpoint_{w.run}.json'
    if w.bucket is not None:
        blob=w.bucket.blob(w.prefix+'/'+str(checkpoint.relative_to(w.out)))
        if blob.exists():done=json.loads(blob.download_as_text())
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs=[pool.submit(extend_one,t) for t in tasks if t['key'] not in done]
        for f in as_completed(futs):
            a=f.result();done[a['key']]=a
            w.save(checkpoint.name,done);w.progress(len(done)/len(tasks),{'starts_completed':len(done)})
    rows=pd.DataFrame([r for a in done.values() for r in a['rows']])
    w.save(f'extension_cells_{w.run}.csv',rows)
    w.save(f'extension_spec_{w.run}.json',spec)
    small=rows[rows.start_size==.001]
    metrics={'bt_window_cells':int(rows.loc[(rows.kind=='BT')|((rows.kind=='F4')&(rows.kappa_target==0))].drop_duplicates(['draw','lam','alpha']).unstable.sum()),
             'probit_window_cells':int(rows.loc[rows.kind=='probit'].drop_duplicates(['draw','lam','alpha']).unstable.sum()),
             'label_agreement':float(small.agreement_c5.mean()) if len(small) else None,
             'label_agreement_large':float(rows.loc[rows.start_size==1].agreement_c5.mean()) if (rows.start_size==1).any() else None,
             'trajectory_count':len(rows),'unresolved_trajectories':int((rows.label=='unresolved').sum()),
             'budget_censored':int((rows.extension_status=='budget_censored').sum()),'solver_failures':int((rows.extension_status=='solver_failure').sum())}
    state={k:float(rows[k].max()) for k in ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa']}
    state.update(source_run=run,shard=index,scope='selected C4 extensions only; merge by source and cell identity, never average shard metrics',
                 horizon_cap=1e9,original_arms_outstanding=['r0305','r0308','r0330','r0346'])
    report=w.raw/f'extension_section_{w.run}.md'
    report.write_text(f'C4 shard {index}, source {run}: {len(rows)} starts measured; unresolved {metrics["unresolved_trajectories"]}; wall-budget censored {metrics["budget_censored"]}. This subset is not a block-level score.\n')
    w.upload(report)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(5,3));counts=rows.label.value_counts();ax.bar(counts.index,counts.values,color='#0072B2')
    ax.set(ylabel='Selected trajectory starts',title=f'C4 extension {run}, shard {index}');fig.tight_layout()
    fd=w.out/'shared/figures';fd.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf']:
        dest=fd/f'block3_extension_{w.run}.{ext}';fig.savefig(dest,dpi=150);w.upload(dest)
        if w.bucket is not None:w.bucket.blob(w.prefix+'/keep/figures/'+dest.name).upload_from_filename(str(dest))
    w.finish(metrics,state)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int,required=True);args=ap.parse_args();extension(args.shard)
