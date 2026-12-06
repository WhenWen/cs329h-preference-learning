"""Run remotely after all comparisons finish; prefixes are explicit reader inputs."""
import argparse
import csv
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from google.cloud import storage
from sim.block07.run import Store

def edge_brackets(rows,field):
    rows=sorted(rows,key=lambda r:r['alpha']);edges=[]
    for a,b in zip(rows,rows[1:]):
        if a.get(field) is None or b.get(field) is None:continue
        if a[field]*b[field]<0:
            robust=True
            if field=='amplitude_growth_rate':
                robust=all(r.get('growth_block_low') is not None and
                           r['growth_block_low']*r['growth_block_high']>0 for r in (a,b))
            edges.append({'alpha_low':a['alpha'],'alpha_high':b['alpha'],
                          'direction':'enter' if a[field]<0 else 'exit','robust_signs':robust})
    return edges

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prefix-file',required=True)
    ap.add_argument('--expected-cells',type=int,default=2184);args=ap.parse_args()
    # A JSON list of exact LOOP_GCS_DIR prefixes, including the four completed controls.
    prefixes=json.loads(Path(args.prefix_file).read_text());client=storage.Client();blobs=[]
    for prefix in prefixes:
        bucket,_,key=prefix[5:].partition('/')
        blobs.extend(b for b in client.list_blobs(bucket,prefix=key+'/shared/results/07b/') if b.name.endswith('-comparison.json'))
    with ThreadPoolExecutor(max_workers=16) as pool:results=list(pool.map(lambda b:json.loads(b.download_as_text()),blobs))
    cells={}
    for row in results:
        assert row['cell_id'] not in cells,('duplicate production cell',row['cell_id'])
        assert row['replay_passed'],('unqualified replay',row['cell_id'])
        cells[row['cell_id']]=row
    assert len(cells)==args.expected_cells,('missing production cells',len(cells),args.expected_cells)
    groups={};flat=[]
    for row in cells.values():
        p=row['parameters']
        for b in row['batches']:
            rec={**p,**{k:v for k,v in b.items() if isinstance(v,(int,float,str,bool)) or v is None},
                 'role':row['role'],'noise_law_slope':row['noise_law_slope'],'label':row['label'],'label_agreement':row['label_agreement']}
            flat.append(rec)
            if p['algorithm']=='reward':
                key=tuple(p[k] for k in ('family','n','c','weight_index','tau','lam','start','fixed_b_sensitivity'))+(b['B'],)
                groups.setdefault(key,[]).append(rec)
    edge_rows=[]
    for key,rows in groups.items():
        edge_rows.append({'group':key,'empirical':edge_brackets(rows,'amplitude_growth_rate'),
                          'discrete_reference':edge_brackets(rows,'max_real_eigenvalue'),
                          'flow_reference':edge_brackets(rows,'flow_max_real_eigenvalue')})
    selected=[r for r in cells.values() if r['role']=='disagreement'];slopes=[r['noise_law_slope'] for r in selected if r['noise_law_slope'] is not None]
    small=[r for r in cells.values() if r['parameters']['start']==.001 and not r['parameters']['fixed_b_sensitivity']]
    resolved=[r for r in small if r['label_agreement'] is not None]
    metrics={'noise_law_slope':float(np.median(slopes)) if slopes else None,
             'label_agreement':float(np.mean([r['label_agreement'] for r in resolved])) if resolved else None,
             'small_start_cells':len(small),'unresolved_small_start_cells':len(small)-len(resolved),
             'label_agreement_strict':sum(r['label_agreement'] or 0 for r in small)/len(small),
             'cells':len(cells),'disagreement_cells':len(selected)}
    out=Path(os.environ['LOOP_RUN_DIR']);store=Store(out);dest=out/'shared/results/07b';dest.mkdir(parents=True,exist_ok=True)
    path=dest/f'{os.environ["LOOP_RUN_ID"]}-edges.json';path.write_text(json.dumps(edge_rows));store.put(path)
    path=dest/f'{os.environ["LOOP_RUN_ID"]}-all-cells.csv';fields=sorted(set().union(*(r.keys() for r in flat)))
    with path.open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(flat)
    store.put(path)
    state={'scope':'complete four-batch read','edge_file':os.environ['LOOP_GCS_DIR']+'/shared/results/07b/'+os.environ['LOOP_RUN_ID']+'-edges.json'}
    for k in ('exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa'):
        vs=[r[k] for r in flat if r.get(k) is not None];state[k]=float(np.mean(vs)) if vs else None
    result={'metrics':metrics,'state':state,'cost':0.,'tracking_url':None}
    (out/'result.json').write_text(json.dumps(result));store.put(out/'result.json')
    (out/'progress.jsonl').write_text(json.dumps({'fraction':1.,'metrics':metrics})+'\n');print(json.dumps(result))

if __name__=='__main__':main()
