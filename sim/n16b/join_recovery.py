"""Join repairs only into previously unresolved cells; all original denominators retained."""
import concurrent.futures,gzip,json,os,statistics,time,collections
from pathlib import Path
from google.cloud import storage
from sim.n16b import driver as d
from sim.n16b.final_read import read_blob,stats

def main():
 out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True);t0=time.monotonic();client=storage.Client()
 blob=client.bucket('marin-us-central1').blob('kaiyuew/research-loop/rloop-73aae347-r6086/keep/run/cells.jsonl.gz')
 rows=[json.loads(x) for x in gzip.decompress(blob.download_as_bytes()).decode().splitlines()]
 original=[dict(r) for r in rows];where={(r['run'],r['matrix'],r['cell_index']):i for i,r in enumerate(rows)}
 runs=json.loads((Path(__file__).parent/'final_inputs/recovery-runs.json').read_text());d.progress(out,0,recovery_runs=len(runs));repaired=set();audit=[]
 def load(run):
  rr=[json.loads(x) for x in read_blob(run['store'],'recovered.jsonl').splitlines()]
  return run,rr
 with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
  for j,(run,rr) in enumerate(ex.map(load,runs)):
   for new in rr:
    key=(new['source_run'],new['matrix'],new['source_cell_index']);assert key not in repaired
    i=where[key];old=rows[i];assert not old.get('resolved')
    rows[i]=dict(old,**new,recovery_run=run['run']);repaired.add(key)
   audit.append(dict(run=run['run'],rows=len(rr)))
   if j%20==0:d.progress(out,.8*(j+1)/len(runs),runs_read=j+1)
 assert len(repaired)==15052,len(repaired)
 def small(rs):return [r for r in rs if r.get('start')=='small' and r.get('score_eligible',True)]
 before=small(original);after=small(rows);assert len(before)==len(after)==153148
 byarm=[]
 for run in sorted({r['run'] for r in before}):
  a=stats([r for r in before if r['run']==run]);b=stats([r for r in after if r['run']==run]);assert a['n']==b['n'];byarm.append(dict(run=run,original=a,recovered=b))
 summary=dict(original=stats(before),recovered=stats(after),original_median=statistics.median(a['original']['strict'] for a in byarm),recovered_median=statistics.median(a['recovered']['strict'] for a in byarm),patched_cells=len(repaired),recovery_runs=len(runs),original_resolved_cells_unchanged=True)
 d.write(out/'summary.json',summary);d.write(out/'arm-comparison.json',byarm);d.write(out/'read-audit.json',audit)
 with gzip.open(out/'joined-cells.jsonl.gz','wt') as f:
  for r in rows:f.write(json.dumps(d.clean(r))+'\n')
 groups=[]
 for ti in range(13):groups.append(dict(tau_index=ti,original=stats([r for r in before if r['tau_index']==ti]),recovered=stats([r for r in after if r['tau_index']==ti])))
 d.write(out/'by-tau.json',groups)
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(6.3,3.5))
 for key in ('original','recovered'):ax.plot(d.TAUS,[r[key]['strict'] for r in groups],'o-',label=key)
 ax.axhline(.95,c='gray',ls=':');ax.set(xscale='log',xlabel='KL strength tau',ylabel='Strict pooled agreement',ylim=(0,1.03));ax.legend();fig.tight_layout()
 for ext in ('png','pdf'):fig.savefig(out/('recovery-comparison.'+ext),dpi=180)
 d.write(out/'result.json',dict(metrics={'label_agreement':summary['recovered']['strict'],'original_label_agreement':summary['original']['strict'],'n_small':len(after),'n_unresolved':summary['recovered']['unresolved']},state={'scope':'Same original denominator; original scores preserved','wall_seconds':time.monotonic()-t0},cost=0.,tracking_url=None));d.progress(out,1,**summary);print(json.dumps(summary))
if __name__=='__main__':main()
