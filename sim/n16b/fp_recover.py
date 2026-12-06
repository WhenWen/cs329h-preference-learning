"""Repair only archived failed static roots from adjacent successful temperatures."""
import json,os,time
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sim.n16b import driver as d

def main():
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True);t0=time.monotonic()
    targets=json.loads((Path(__file__).parent/'final_inputs/static-failures.json').read_text());sources=json.loads(d.DATA.read_text());result=[]
    if not targets:raise RuntimeError('No failed roots to repair')
    d.progress(out,0,roots=len(targets))
    for j,entry in enumerate(targets):
        old=entry['old'];P=np.array(sources[old['matrix']]['matrices'][old['view']]);n=len(P);attempts=[];found=None
        starts=sorted(entry['starts'],key=lambda s:abs(np.log(s['tau']/old['tau'])))
        for s in starts:
            try:
                xx=np.array(s['x'])
                for tt in np.geomspace(s['tau'],old['tau'],65)[1:]:xx,res=d.fixed_point(P,float(tt),old['lam'],old['algo'],x0=xx)
                assert res<1e-9
                found=(xx,res);attempts.append({'from_tau':s['tau'],'ok':True});break
            except Exception as e:attempts.append({'from_tau':s['tau'],'error':str(e)})
        row=dict(old,repair_attempts=attempts)
        if found:
            x,res=found;p=softmax(x);sys=d.damped.System(P,np.ones(n)/n,old['tau'],old['lam'],old['algo']);info=d.matrix_info(P);bwin=old['borda_winners'];borda=np.zeros(n);borda[bwin]=1/len(bwin)
            roff,err=d.core.bt_fit_batch(P,np.ones((1,n))/n,tol=1e-14);scores=np.array(info['borda_scores']);top=np.flatnonzero(p>=p.max()-1e-10).tolist()
            row.update(ok=True,residual=res,x=x,p=p,top=top,top_disjoint_borda=not any(i in bwin for i in top),l1_maximal_lottery=float(abs(p-info['maximal_lottery']).sum()),l1_nash_set=d.nash_set_distance(P,p),l1_borda_winner_policy=float(abs(p-borda).sum()),l1_offpolicy_bt=float(abs(p-softmax(roff[0]/old['tau'])).sum()),ranks_changed_borda=int(np.sum(np.argsort(-p)!=np.argsort(-scores))),exploitability_E0=sys.E0(p),regularized_gap_Etau=sys.Etau(p),min_p=float(p.min()))
        result.append(row);d.progress(out,(j+1)/len(targets),repaired=sum(x.get('ok',False) for x in result),requested=len(targets))
    d.write(out/'repairs.json',result);d.write(out/'original.json',[r['old'] for r in targets]);good=sum(r.get('ok',False) for r in result)
    d.write(out/'result.json',dict(metrics={'label_agreement':None,'static_roots_repaired':good,'static_roots_requested':len(targets)},state={'scope':'Static root repair, never dynamical agreement','wall_seconds':time.monotonic()-t0},cost=0.,tracking_url=None))
    print(json.dumps({'repaired':good,'requested':len(targets)}))
if __name__=='__main__':main()
