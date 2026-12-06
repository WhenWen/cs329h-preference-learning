"""Read a frozen partial snapshot on compute hosts; retain missing-item bounds."""
import collections, hashlib, json, os
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components
from sim.n16.run import summarize


def classify(P, tol=1e-3):
    P=np.asarray(P);n=len(P);edge=(P-.5>=tol);np.fill_diagonal(edge,False)
    strict=np.flatnonzero(edge.sum(axis=1)==n-1).tolist()
    weak=np.flatnonzero(edge.sum(axis=0)==0).tolist()
    count,labels=connected_components(edge,directed=True,connection='strong')
    groups=[np.flatnonzero(labels==k).tolist() for k in range(count)]
    incoming=[any(edge[i,j] for i in range(n) for j in g if i not in g) for g in groups]
    cyclic=[len(g)>1 for g in groups]
    top_cycle=any(c and not inc for c,inc in zip(cyclic,incoming))
    status='strict' if strict else ('weak_only' if weak else 'none')
    assert weak or top_cycle
    return {'winner_status':status,'strict_winners':strict,'weak_winners':weak,'any_cycle':any(cyclic),'top_cycle':top_cycle,'lower_cycle':any(c and inc for c,inc in zip(cyclic,incoming)),'components':groups,'tie_tolerance':tol}


def controls():
    P=np.full((3,3),.5)
    assert classify(P)['winner_status']=='weak_only' and not classify(P)['any_cycle']
    P=np.array([[.5,.8,.2],[.2,.5,.8],[.8,.2,.5]])
    assert classify(P)['winner_status']=='none' and classify(P)['top_cycle']
    Q=np.full((4,4),.5);Q[1:,1:]=P;Q[0,1:]=.8;Q[1:,0]=.2
    c=classify(Q);assert c['winner_status']=='strict' and c['lower_cycle'] and not c['top_cycle']
    Q[0,1:]=.5;Q[1:,0]=.5
    c=classify(Q);assert c['winner_status']=='weak_only' and c['top_cycle']
    T=np.array([[.5,.5005],[.4995,.5]])
    assert classify(T)['winner_status']=='weak_only' and not classify(T)['any_cycle']
    T=np.array([[.5,.502],[.498,.5]])
    assert classify(T)['winner_status']=='strict'


def main():
    controls();base=Path('sim/n16/early_snapshot');out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True,parents=True)
    def progress(f,m):
        with (out/'progress.jsonl').open('a') as h:h.write(json.dumps({'fraction':f,'metrics':m})+'\n')
    progress(0,{'classification_control_pass':1})
    audit=json.loads((base/'audit.json').read_text());arms=audit['arms'];statuses=collections.Counter(x['ledger']['status'] for x in arms)
    bad=[];resets=[];long=[]
    for x in arms:
        run=x['ledger']['id'];ps=x['progress'];fractions=[p.get('fraction',0) for p in ps]
        if any(b<a for a,b in zip(fractions,fractions[1:])):resets.append(run)
        def finite(v):
            if isinstance(v,float):return np.isfinite(v)
            if isinstance(v,dict):return all(finite(y) for y in v.values())
            if isinstance(v,list):return all(finite(y) for y in v)
            return True
        if not finite(ps) or x['parse_error']:bad.append(run)
        wall=x['ledger'].get('state_variables',{}).get('wall_seconds')
        if wall and wall>1200:long.append({'run':run,'seconds':wall,'arm':x['ledger']['arm']})
    judges=json.loads(Path('sim/n16/judges.json').read_text());digest=hashlib.sha256(Path('sim/n16/items.json').read_bytes()).hexdigest()
    grouped={};sources=[]
    for path in sorted((base/'artifacts').glob('*/matrices.jsonl')):
        result=json.loads((path.parent/'result.json').read_text());s=result['state'];judge=s['judge']
        assert s['manifest_sha256']==digest and s['revision']==judges[judge]['revision'] and s['analysis_version']==2
        for line in path.read_text().splitlines():
            r=json.loads(line);key=(judge,r['id'])
            assert key not in grouped
            r['source_run']=path.parent.name;grouped[key]=r
        sources.append(path.parent.name)
    assert grouped,'No completed matrices'
    rows=[];joint=[];selected=[]
    for judge in judges:
        for dataset,total in [('mt',160),('alpaca',200),('all',360)]:
            records=[r for (j,_),r in grouped.items() if j==judge and (dataset=='all' or r['dataset']==dataset)]
            if not records:continue
            rows.append({'judge':judge,'dataset':dataset,**summarize(records,total)})
            for order in ['average','logit_average','first','reverse']:
                classes=[classify(r['matrices'][order]) for r in records]
                counts=collections.Counter((c['winner_status'],c['any_cycle']) for c in classes)
                joint.append({'judge':judge,'dataset':dataset,'order':order,'observed':len(records),'full_denominator':total,'unobserved':total-len(records),'joint_counts':[{'winner_status':k[0],'any_cycle':k[1],'count':v} for k,v in sorted(counts.items())], 'top_cycles':sum(c['top_cycle'] for c in classes),'lower_cycles':sum(c['lower_cycle'] for c in classes),'tie_tolerance':.001})
                if dataset!='all':
                    for r,c in zip(records,classes):
                        if c['winner_status']=='none' or (c['winner_status']!='none' and c['lower_cycle']):
                            selected.append({'judge':judge,'dataset':dataset,'id':r['id'],'source_run':r['source_run'],'order':order,'classification':c,'matrix':r['matrices'][order],'stratum':'no_weak_winner' if c['winner_status']=='none' else 'winner_lower_cycle','sample_key':hashlib.sha256(('0|'+judge+'|'+r['id']+'|'+order).encode()).hexdigest()})
    # Every no-weak-winner matrix; 10 per judge/order lower-cycle stratum, seed 0 hash order.
    chosen=[s for s in selected if s['stratum']=='no_weak_winner'];lower=collections.defaultdict(list)
    for s in selected:
        if s['stratum']=='winner_lower_cycle':lower[(s['judge'],s['order'])].append(s)
    for ss in lower.values():chosen.extend(sorted(ss,key=lambda s:s['sample_key'])[:10])
    report={'snapshot_utc':audit['utc'],'arm_counts':dict(statuses),'progress_files':sum(x['progress_exists'] for x in arms),'progress_rows':sum(len(x['progress']) for x in arms),'bad_progress':bad,'fraction_resets':resets,'completed_over_20min':long,'completed_sources':sources,'summary':rows,'joint_classification':joint,'selected_dynamics_matrices':len(chosen),'scope':'completed matrices only, full frozen denominators; no population model extrapolation','classification_control_pass':1}
    (out/'early_report.json').write_text(json.dumps(report,indent=2));(out/'dynamics_matrices.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in chosen))
    progress(.8,{'cells':len(grouped)})
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rr=[r for r in rows if r['dataset']=='all'];fig,ax=plt.subplots(figsize=(8,4))
    for i,r in enumerate(rr):
        for shift,key,color,label in [(-.13,'share_no_condorcet','#0072B2','Probability average'),(.13,'share_no_condorcet_single_order','#D55E00','Single order mean')]:
            lo=r[key];hi=r[key+'_upper_bound'];ax.plot([lo,hi],[i+shift]*2,color=color,lw=5,label=label if i==0 else None);ax.plot(lo,i+shift,'o',color=color)
    ax.set_yticks(range(len(rr)),[r['judge'].split('/')[-1]+f" ({r['items']}/360)" for r in rr]);ax.set_xlim(0,1);ax.set_xlabel('Full-sample share without strict Condorcet winner: lower–upper bounds');ax.set_title('R5 partial read: missing prompts remain unknown\nOriginal 1e-8 winner tolerance; separate joint table uses 1e-3');ax.legend();fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'n16-early-bounds.{ext}',dpi=180)
    result={'metrics':{'completed_cells':len(grouped),'classification_control_pass':1,'share_no_condorcet':None,'share_no_condorcet_single_order':None},'state':{'scope':'partial read; judge-specific estimates in early_report.json','exploitability_E0':None,'regularized_gap_Etau':None,'max_real_eigenvalue':None,'oscillation_amplitude':None,'cyclic_share_kappa':None},'cost':0.0,'tracking_url':None}
    (out/'result.json').write_text(json.dumps(result));progress(1,result['metrics'])
    print(json.dumps({k:report[k] for k in ['arm_counts','progress_files','progress_rows','bad_progress','fraction_resets','completed_over_20min','selected_dynamics_matrices']}))
    print(json.dumps(rows))

if __name__=='__main__':main()
