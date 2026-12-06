"""n21 launch driver. Preparation never imports the fitting module."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

START=time.time()
STATES=['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa']

def outdir():
    p=Path(os.environ['LOOP_RUN_DIR']); p.mkdir(parents=True,exist_ok=True); return p

def write(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def progress(f,**m):
    row=json.dumps(dict(fraction=f,metrics=m),allow_nan=False)
    with (outdir()/'progress.jsonl').open('a') as stream: stream.write(row+'\n')
    print(row,flush=True)
def result(metrics,state=None):
    metrics={'datasets_positive_heldout_gain_ci_above_0':None,'label_agreement':None,**metrics}
    write(outdir()/'result.json',dict(metrics=metrics,state={**dict.fromkeys(STATES),**(state or {})},cost=0.,tracking_url='',
                                   cpu_seconds=time.time()-START,accelerator_hours=0.))
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def client():
    from google.cloud import storage
    return storage.Client()
def blob(uri):
    if not uri.startswith('gs://'): raise ValueError('CPU requires gs store')
    b,_,p=uri[5:].partition('/'); return client().bucket(b).blob(p)
def upload(path,uri): blob(uri).upload_from_filename(str(path))
def download(uri,path): blob(uri).download_to_filename(str(path))
def codegroup(x,salt,k):
    return int(hashlib.sha256((f'n21:seed0:{salt}:'+str(x)).encode()).hexdigest()[:16],16)%k

def prepare(a):
    from sim.n21.data import load
    import numpy as np
    progress(0.,dataset=a.dataset,stage='load')
    df,meta=load(a.dataset)
    groups={}
    for scheme in ['prompt','rater']:
        if scheme=='rater' and (df.rater=='').all(): continue
        ids=sorted(df[scheme].unique())
        groups[scheme]={g:dict(outer=codegroup(g,'outer',5),inner=codegroup(g,'inner',3)) for g in ids}
        df['outer_'+scheme]=df[scheme].map(lambda g:groups[scheme][g]['outer'])
        df['inner_'+scheme]=df[scheme].map(lambda g:groups[scheme][g]['inner'])
    # Count aggregation is lossless for each grouping and outcome; it never splits a vote.
    keys=[c for c in df if c not in ['win','loss','tie']]
    df=df.groupby(keys,dropna=False,sort=True)[['win','loss','tie']].sum().reset_index()
    datafile=outdir()/'source.parquet'; df.to_parquet(datafile,index=False)
    splitfile=outdir()/'splits.json'; write(splitfile,groups)
    prefix=os.environ['LOOP_GCS_DIR'].rstrip('/')+'/keep/n21'
    upload(datafile,prefix+'/source.parquet'); upload(splitfile,prefix+'/splits.json')
    coverage=[]
    for scheme in groups:
        other='rater' if scheme=='prompt' else 'prompt'
        for fold in range(5):
            test=df['outer_'+scheme]==fold; train=~test
            overlap=set(df.loc[test,other])-set([''])
            strict=train & ~df[other].isin(overlap)
            coverage.append(dict(scheme=scheme,fold=fold,train_votes=float(df.loc[train,['win','loss','tie']].to_numpy().sum()),
              strict_train_votes=float(df.loc[strict,['win','loss','tie']].to_numpy().sum()),
              test_votes=float(df.loc[test,['win','loss','tie']].to_numpy().sum()),
              other_identity_overlap=len(set(df.loc[train,other])&overlap)))
    manifest=dict(dataset=a.dataset,seed=0,split_algorithm='SHA256(n21:seed0:{outer|inner}:group) modulo {5|3}',
        data_uri=prefix+'/source.parquet',data_sha256=digest(datafile),split_uri=prefix+'/splits.json',
        split_sha256=digest(splitfile),rows=len(df),votes=float(df[['win','loss','tie']].to_numpy().sum()),
        schemes=list(groups),items=sorted(set(df.a)|set(df.b)),source=meta,coverage=coverage,
        source_run=os.environ['LOOP_RUN_ID'],phase='pre-fit frozen design')
    write(outdir()/'manifest.json',manifest); upload(outdir()/'manifest.json',prefix+'/manifest.json')
    progress(1.,dataset=a.dataset,rows=len(df)); result(dict(preparation_pass=1,dataset=a.dataset,rows=len(df),votes=manifest['votes']))

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare'); q.add_argument('dataset')
    q=sub.add_parser('responses-prepare'); q.add_argument('dataset')
    q=sub.add_parser('responses'); q.add_argument('dataset'); q.add_argument('--shard',type=int,required=True)
    q=sub.add_parser('control')
    q=sub.add_parser('judge'); q.add_argument('--group',type=int,required=True)
    q=sub.add_parser('qualify'); q.add_argument('--uri',required=True)
    q=sub.add_parser('fit'); q.add_argument('dataset'); q.add_argument('--scheme',default='prompt'); q.add_argument('--fold',type=int,required=True)
    q.add_argument('--strict',action='store_true'); q.add_argument('--jobs',type=int,default=8)
    q=sub.add_parser('read'); q.add_argument('--registry',required=True)
    q=sub.add_parser('read-responses'); q.add_argument('--registry',required=True)
    a=p.parse_args()
    if a.command=='prepare': prepare(a)
    elif a.command=='read-responses':
        from sim.n21.responses import read as rr
        rr(a)
    elif a.command=='responses-prepare':
        from sim.n21.responses import prepare as rp
        rp(a)
    elif a.command=='responses':
        from sim.n21.responses import run as rr
        rr(a)
    elif a.command=='judge':
        from sim.n21.judges import run
        run(a)
    elif a.command=='qualify':
        f=outdir()/'method-control.json';download(a.uri,f)
        qualification=json.loads(Path('sim/n21/control-qualification.json').read_text())
        if digest(f)!=qualification['artifact_sha256'] or digest('sim/n21/model.py')!=qualification['model_sha256']:
            raise ValueError('Control artifact or fitted model implementation changed')
        rows=json.loads(f.read_text())['rows']
        full=[r for r in rows if r['d']==8]
        if len(full)!=4 or not all(r['success'] and r['error']<=1e-3 for r in full):raise ValueError('Control qualification failed')
        if not all(r['error']>.01 for r in rows if r['d']==0):raise ValueError('BT separation failed')
        result(dict(method_control_pass=1,source_uri=a.uri,full_rank_max_probability_error=max(r['error'] for r in full)))
        progress(1.,method_control_pass=1)
    elif a.command=='control':
        from sim.n21.analysis import control
        control(a)
    elif a.command=='fit':
        from sim.n21.analysis import outer
        outer(a)
    else:
        from sim.n21.analysis import read
        read(a)
if __name__=='__main__':main()
