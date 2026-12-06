"""Analytic log-p reward-curvature scales for untested slow modes; no false stability certificates."""
import gzip,json,os,time,collections
from pathlib import Path
import numpy as np
from scipy.special import logsumexp,log_softmax,log_expit
from google.cloud import storage
from sim.n16b import driver as d

def main():
 out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True);t0=time.monotonic();client=storage.Client();bucket=client.bucket('marin-us-central1');prefix='kaiyuew/research-loop/rloop-73aae347-r6086/keep/run/'
 def rows(name):return [json.loads(x) for x in gzip.decompress(bucket.blob(prefix+name).download_as_bytes()).decode().splitlines()]
 fixed=rows('fixed.jsonl.gz');xx={(r['matrix'],r['tau_index'],r['lam']):np.array(r['x']) for r in fixed if r['view']=='logit_average' and r['algo']=='dpo'}
 cells=rows('unresolved-inventory.jsonl.gz');sources=json.loads(d.DATA.read_text());data=[];counts=collections.Counter();cache={}
 for c in cells:
  if c['kind']!='flow' or c.get('start')!='small' or c.get('required_horizon',0)<=1e9:continue
  key=(c['matrix'],c['tau_index'],c['lam'])
  if key not in cache:
   x=xx[key];lp=log_softmax(x);r=c['tau']*x;n=len(x);diff=r[:,None]-r[None,:];lw=log_expit(diff)+log_expit(-diff);np.fill_diagonal(lw,-np.inf)
   lm=np.logaddexp(np.log((1-c['lam'])/n) if c['lam']<1 else -np.inf,np.log(c['lam'])+lp);logh=lm+logsumexp(lw+lm[None,:],axis=1);a=int(np.argmax(lp));off=[i for i in range(n) if i!=a];P=np.array(sources[c['matrix']]['matrices']['logit_average']);strict=bool(all(P[a,j]>.5 for j in off))
   cache[key]=(lp,logh,off,strict)
  lp,logh,off,strict=cache[key];lr=np.log(c['alpha'])+logh;candidate=bool(c.get('max_real_eigenvalue',0)<0 and strict and lp.max()>np.log(1-1e-6))
  label='vertex-stable-slow-candidate' if candidate else 'slow-sign-unresolved'
  counts[label]+=1
  data.append({k:c.get(k) for k in ('run','matrix','cell_index','tau','alpha','lam','theory','max_real_eigenvalue','required_horizon')}|dict(classification=label,certified_stable=False,log_p=lp.tolist(),log_reward_diagonal_decay=lr.tolist(),off_support_indices=off,log_30_efold_reward_diagonal_times=(np.log(30)-lr).tolist(),strict_vertex_winner=strict))
 d.write(out/'slow-classification.json',data);summary=dict(n_small_flow_horizon_over_1e9=len(data),counts=dict(counts),certified_stable_slow=0,scope='alpha H_ii is an exact frozen-policy reward-curvature scale, NOT an eigenvalue of the coupled system; candidates remain untested under C5',wall_seconds=time.monotonic()-t0)
 d.write(out/'summary.json',summary);d.write(out/'result.json',dict(metrics={'label_agreement':None,**dict(counts)},state=summary,cost=0.,tracking_url=None));d.progress(out,1,**summary);print(json.dumps(summary))
if __name__=='__main__':main()
