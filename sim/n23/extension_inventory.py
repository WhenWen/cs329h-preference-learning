"""Read completed original n23 bundles; never launch a duplicate trajectory."""
import argparse,gzip,hashlib,json,os,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from sim.n23.prepare import fetch
from sim.n16b import driver as d
from sim.n23.dynamics import score,STATE


def disposition(r):
    if r.get('resolved'):return 'resolved'
    if r.get('label')=='pending_parent':return 'reserved_parent'
    if r.get('t_end',0)>=1e9:return 'horizon_cap'
    if r.get('label')=='converged':return 'converged_theory_unqualified'
    return 'extend'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',required=True);a=ap.parse_args()
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    sources=json.loads(Path(a.sources).read_text());stats=Counter();labels=Counter();rows=[];tasks=[];summaries=[];seen=set()
    def read(s):
        raw=fetch(s['store'].rstrip('/')+'/keep/run/cells.jsonl')
        return s,hashlib.sha256(raw).hexdigest(),[json.loads(l) for l in raw.splitlines() if l.strip()]
    with gzip.open(out/'retained-unresolved.jsonl.gz','wt') as retained:
        with ThreadPoolExecutor(32) as pool:
            for i,(s,sha,rr) in enumerate(pool.map(read,sources)):
                sub=Counter()
                for r in rr:
                    key=(r['matrix'],r['cell_key']);assert key not in seen,key;seen.add(key)
                    r=dict(r,parent_run=s['run'],parent_store=s['store'],parent_cells_sha256=sha)
                    why=disposition(r);sub[why]+=1;stats[why]+=1;labels[(r.get('label'),r.get('theory'))]+=1
                    if why=='extend':tasks.append(r)
                    elif not r.get('resolved'):retained.write(json.dumps(dict(r,extension_disposition=why))+'\n')
                    rows.append({k:r.get(k) for k in ['start','resolved','agree']})
                summaries.append(dict(s,sha256=sha,rows=len(rr),dispositions=dict(sub)))
                d.progress(out,(i+1)/len(sources),parents_read=i+1,extension_cells=len(tasks))
    shards=[]
    for i in range(0,len(tasks),64):
        name=f'extension-{i//64:05d}.json.gz';payload=json.dumps(tasks[i:i+64]).encode();raw=gzip.compress(payload)
        (out/name).write_bytes(raw);shards.append(dict(file=name,cells=len(tasks[i:i+64]),sha256=hashlib.sha256(raw).hexdigest()))
    summary=dict(parents=len(sources),rows=len(rows),dispositions=dict(stats),shards=shards,sources=summaries,
                 labels=[dict(label=k[0],theory=k[1],count=v) for k,v in labels.items()],original_score=score(rows))
    d.write(out/'extension-manifest.json',summary)
    d.write(out/'result.json',dict(metrics=dict(**score(rows),extension_cells=len(tasks),extension_shards=len(shards)),
           state={**{k:None for k in STATE},'dispositions':dict(stats)},cost=(time.monotonic()-start)/3600,tracking_url=''))
    print(json.dumps({k:v for k,v in summary.items() if k not in ['sources','shards']}),flush=True)
if __name__=='__main__':main()
