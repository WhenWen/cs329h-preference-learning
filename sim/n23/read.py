"""Complete pooled reader. Pass a JSON list of exact production stores after all shards end."""
import argparse,csv,gzip,hashlib,json,os,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import numpy as np
from sim.n23.prepare import fetch
from sim.n23.dynamics import TAUS,score
from sim.n16b import driver as d


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stores',required=True);ap.add_argument('--mixture-parent');ap.add_argument('--extensions',help='JSON list of qualified extension run/store receipts');args=ap.parse_args();started=time.monotonic()
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    with gzip.open('sim/n23/data/production.json.gz','rt') as f:manifest=json.load(f)
    matrices=manifest['matrices'];sources=json.loads(Path(args.stores).read_text())
    def read(s):
        b=s['store'].rstrip('/')+'/keep/run/'
        result=json.loads(fetch(s['store'].rstrip('/')+'/result.json'))
        if not result.get('metrics',{}).get('cells_small'):raise RuntimeError('Not a production result '+s['run'])
        raw=fetch(b+'cells.jsonl');sha=hashlib.sha256(raw).hexdigest()
        return s,[dict(json.loads(l),parent_cells_sha256=sha) for l in raw.splitlines() if l.strip()]
    cells={};provenance=[]
    with ThreadPoolExecutor(16) as pool:
        for s,rr in pool.map(read,sources):
            for r in rr:
                key=(r['matrix'],r['cell_key'])
                if key in cells:raise RuntimeError('Duplicate production cell '+str(key))
                cells[key]=dict(r,run=s['run'])
            provenance.append(s);d.progress(out,.8*len(provenance)/len(sources),read_arms=len(provenance))
    expected=len(matrices)*len(TAUS)*25*2*6
    if len(cells)!=expected:raise RuntimeError(f'Incomplete pooled reader: {len(cells)}/{expected}')
    original_rows=list(cells.values());extension_receipts=[]
    if args.extensions:
        from sim.n23.extension_overlay import overlay
        extension_receipts=json.loads(Path(args.extensions).read_text())
        for receipt in extension_receipts:
            raw=fetch(receipt['store'].rstrip('/')+'/keep/run/cells.jsonl')
            overlay(cells,[json.loads(l) for l in raw.splitlines() if l.strip()],receipt['run'])
        d.write(out/'extension-provenance.json',extension_receipts)
    rows=list(cells.values())
    pending=[r for r in rows if r.get('label')=='pending_parent']
    if pending:
        if not args.mixture_parent:raise RuntimeError('Pass complete n16l raw rows with --mixture-parent before final-read')
        pp=[json.loads(l) for l in Path(args.mixture_parent).read_text().splitlines() if l.strip()]
        parent={(r['rank'],r['tau_index'],r['alpha_index'],r['start']):r for r in pp}
        for r in pending:
            ai=int(np.argmin(abs(d.ALPHAS-r['alpha'])))
            key=(r['rank'],8,ai,r['start'])
            if key not in parent:raise RuntimeError('Missing reserved parent observation '+str(key))
            pr=parent[key];pr={k.replace('e+','e'):v for k,v in pr.items()}
            if pr.get('t_end',0)<1e7 or pr.get('wall') or pr.get('error'):
                r.update(label='parent_unresolved',resolved=False,agree=False,parent_record=pr);continue
            # Saved m checkpoints permit endpoint-distance re-scoring. The original 1e-3
            # verdict remains separate; a missing tail trace cannot certify n23's stricter rule.
            r.update(label='parent_tail_unresolved',resolved=False,agree=False,
                     parent_original_bt_close=pr.get('l1m_1e07',1.)<1e-3,parent_l1_m_dBT=pr.get('l1m_1e07'),
                     parent_record=pr,note='Retain valid parent trajectory; strict tail certificate needs continuation, not replay')
    original_groups=[]
    for source in ['pooled','n16b','n16c','n16g','n11','n17b','n19']:
        rr=original_rows if source=='pooled' else [r for r in original_rows if source in matrices[r['matrix']]['sources']]
        for start in ['small','large']:
            ss=[dict(r,start='small') for r in rr if r['start']==start]
            for panel in ['all','flow','finite_average']:
                pp=ss if panel=='all' else [r for r in ss if r['kind']==panel]
                original_groups.append(dict(source=source,start=start,panel=panel,**score(pp)))
    with (out/'agreement-original.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(original_groups[0]));w.writeheader();w.writerows(original_groups)
    groups=[]
    for source in ['pooled','n16b','n16c','n16g','n11','n17b','n19']:
        rr=rows if source=='pooled' else [r for r in rows if source in matrices[r['matrix']]['sources']]
        for start in ['small','large']:
            ss=[dict(r,start='small') for r in rr if r['start']==start]
            for panel in ['all','flow','finite_average']:
                pp=ss if panel=='all' else [r for r in ss if r['kind']==panel]
                groups.append(dict(source=source,start=start,panel=panel,**score(pp)))
    with (out/'agreement.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(groups[0]));w.writeheader();w.writerows(groups)
    with gzip.open(out/'pooled-cells.jsonl.gz','wt') as f:
        for r in rows:f.write(json.dumps(d.clean(r),allow_nan=False)+'\n')
    d.write(out/'source-manifest.json',provenance)
    confusion=Counter((r.get('theory','unqualified'),r.get('label','unresolved')) for r in rows if r['start']=='small')
    d.write(out/'label-counts.json',[dict(theory=k[0],observed=k[1],cells=n) for k,n in sorted(confusion.items())])
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['n16b','n16c','n16g','n11','n17b','n19'];g=[next(r for r in groups if r['source']==s and r['start']=='small' and r['panel']=='all') for s in names]
    fig,axes=plt.subplots(1,2,figsize=(12,4),gridspec_kw={'width_ratios':[1.2,1]})
    x=np.arange(len(g));axes[0].bar(x-.18,[r['label_agreement'] or 0 for r in g],.36,color='#0072B2',label='Strict')
    axes[0].bar(x+.18,[r['pooled_resolved_only_agreement'] or 0 for r in g],.36,color='#E69F00',label='Resolved only')
    axes[0].set(xticks=x,xticklabels=names,ylim=(0,1.05),ylabel='Theory/observation agreement');axes[0].legend(frameon=False)
    th=sorted({k[0] for k in confusion});ob=sorted({k[1] for k in confusion});z=np.array([[confusion[(a,b)] for b in ob] for a in th])
    im=axes[1].imshow(z,cmap='Blues',aspect='auto');axes[1].set(xticks=range(len(ob)),xticklabels=ob,yticks=range(len(th)),yticklabels=th,xlabel='Observed',ylabel='Predicted')
    axes[1].tick_params(axis='x',rotation=60);fig.colorbar(im,ax=axes[1],label='Cells');fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'n23-pooled.{ext}',dpi=200)
    metrics=score(rows)
    metrics.update({'original_'+k:v for k,v in score(original_rows).items()})
    metrics['extension_arms']=len(extension_receipts)
    state={}
    for k in ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude']:
        vv=[r[k] for r in rows if isinstance(r.get(k),(int,float)) and np.isfinite(r[k])]
        state[k]=float(np.median(vv)) if vv else None
    state['cyclic_share_kappa']=float(np.median([r['cyclic_share_kappa'] for r in matrices]))
    d.write(out/'result.json',dict(metrics=metrics,state=state,cost=(time.monotonic()-started)/3600,tracking_url=''))
    d.progress(out,1,**metrics)
if __name__=='__main__':main()
