"""Repair only cells whose earlier eigenvalue failure prevented recovery."""
import concurrent.futures,gzip,json,os
from pathlib import Path
from google.cloud import storage
from sim.n16b import driver as d
from sim.n16b.recover import one
from sim.n16b.final_read import read_blob,stats
from sim.n16b.rescore import STORE

def main():
 out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True)
 rows=[json.loads(s) for s in gzip.decompress(storage.Client().bucket('marin-us-central1').blob(STORE.split('/',3)[3]+'/keep/run/joined-cells.jsonl.gz').download_as_bytes()).decode().splitlines()]
 cases=[r for r in rows if r.get('label')=='recovery_error' and r.get('max_real_eigenvalue') is None]
 assert cases and sum(r['start']=='small' for r in cases)==4
 sources=json.loads(d.DATA.read_text());records=json.loads((Path(__file__).parent/'final_inputs/records.json').read_text());stores={r['ledger']['id']:r['store'] for r in records}
 tasks=[]
 for r in cases:
  ff=json.loads(read_blob(stores[r['run']],f"matrix-{r['matrix']}/fixed-points.json"))
  f=next(f for f in ff if f['view']=='logit_average' and f['tau_index']==r['tau_index'] and f['lam']==r['lam'] and f['algo']==r['algo'] and f.get('ok'))
  tasks.append((dict(r,P=sources[r['matrix']]['matrices']['logit_average'],x=f['x']),r,180.))
 d.progress(out,0,cases=len(cases))
 with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex: repairs=list(ex.map(one,tasks))
 assert all("KeyError: 'max_real_eigenvalue'" not in (r.get('recovery_error') or '') for r in repairs)
 patches={(r['run'],r['matrix'],r['cell_index']):r for r in repairs}
 updated=[patches.get((r['run'],r['matrix'],r['cell_index']),r) for r in rows]
 small=[r for r in updated if r.get('start')=='small' and r.get('score_eligible',True)]
 summary=dict(**stats(small),repaired_cases=len(repairs),repair_labels=[dict(run=r['run'],matrix=r['matrix'],cell_index=r['cell_index'],start=r['start'],label=r['label'],theory=r.get('theory'),agree=r['agree']) for r in repairs])
 d.write(out/'repairs.json',repairs);d.write(out/'summary.json',summary)
 d.write(out/'result.json',dict(metrics=dict(label_agreement=summary['strict'],n_small=summary['n'],n_agree=summary['agree'],n_unresolved=summary['unresolved'],missing_spectrum_regression_pass=1),state=dict(source='r6572 plus only missing-spectrum repairs',n_repairs=len(repairs)),cost=0.,tracking_url=None))
 d.progress(out,1,**summary);print(json.dumps(summary))
if __name__=='__main__':main()
