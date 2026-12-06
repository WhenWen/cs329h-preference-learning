"""Terminal-attempt review; incomplete horizons remain explicit. Compute hosts only."""
import hashlib
import io
import json
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from google.cloud import storage
from scipy.special import softmax
from sim.n01.experiment import Model,Store
from sim.n01e.experiment import load_parents,region,score,STATE_KEYS

SNAPSHOT=Path('sim/n01e/review_snapshot_j0271.json')


def download(prefix,key):
    bucket,base=prefix[5:].split('/',1)
    blob=storage.Client().bucket(bucket).blob(base.rstrip('/')+'/'+key)
    return blob.download_as_bytes() if blob.exists() else None


def read_cell(task):
    idx,entries,parent=task
    latest=entries[-1]
    run=latest['ledger']['id']
    root=latest['iris_store']['checkpoints']
    result=latest['result'];assert result is not None
    artifact=download(root,'keep/'+result['artifact'])
    if artifact is None:
        artifact=download(latest['iris_store']['store'],'keep/run/'+result['artifact'])
    assert artifact is not None,(idx,run,'missing cell artifact')
    payload=json.loads(artifact)
    assert payload['cell_id']==idx and payload['parent_review']=='r3279'
    for key in ('n','c','tau','alpha','lam','horizon','source_run'):
        assert payload['parent'][key]==parent[key],(idx,key)
    assert payload['parent_csv_sha256']==hashlib.sha256(Path('sim/n01e/parent_misses.csv').read_bytes()).hexdigest()
    model=Model(*(parent[k] for k in ('n','c','tau','alpha','lam')))
    rows=[]
    for factor in (10,100):
        obs=payload['observations'].get(str(factor))
        row={k:parent[k] for k in ('n','c','tau','alpha','lam','horizon','source_run')}
        row.update(cell_id=idx,run=run,region=region(parent),horizon_factor=factor,
                   available=obs is not None,source_status=latest['ledger']['status'])
        if obs is not None:
            assert obs['horizon']==parent['horizon']*factor and obs['solver_success']
            raw=None
            for entry in reversed(entries):
                name=f"cell{idx:03d}_{factor}H_{entry['ledger']['id']}_tail.csv"
                raw=download(entry['iris_store']['checkpoints'],'keep/shared/results/block1/n01e/'+name)
                if raw is not None:break
            assert raw is not None,(idx,factor,'missing tail')
            tail=np.loadtxt(io.BytesIO(raw),delimiter=',',skiprows=1)
            t,p=tail[:,0],tail[:,1:].T
            assert p.shape==(parent['n'],4096) and np.isfinite(tail).all()
            np.testing.assert_allclose(p.sum(axis=0),1.,atol=5e-15,rtol=0)
            assert np.all(p>=0) and np.all(np.diff(t)>0)
            assert t[-1]==obs['horizon'] and t[0]==.8*obs['horizon']
            amp=float(np.ptp(p,axis=1).sum()); l1=float(np.abs(p-1/parent['n']).sum(axis=0).max())
            y=np.asarray(obs['final_centered_coordinates'])
            residual=float(np.linalg.norm(model.rhs(t[-1],y),ord=np.inf))
            np.testing.assert_allclose(p[:,-1],softmax(model.Q@y[model.m:]),atol=1e-14,rtol=1e-12)
            converged=l1<1e-6 and amp<1e-6 and residual<1e-6
            ratio=float(np.ptp(p[:,2048:],axis=1).sum()/max(np.ptp(p[:,:2048],axis=1).sum(),1e-15))
            label='converged' if converged else ('limit cycle' if amp>1e-5 and .5<ratio<2 else 'diverged')
            assert label==obs['label'] and bool(converged)==obs['label_match'],(idx,factor,label,obs['label'])
            np.testing.assert_allclose([amp,l1,residual],[obs['oscillation_amplitude'],obs['l1_tail_max'],obs['residual']],atol=2e-14,rtol=1e-10)
            row.update(obs,tail_source=name,tail_sha256=hashlib.sha256(raw).hexdigest(),
                       tail_recomputed_label=label,tail_recomputed_amplitude=amp,
                       label_audit_pass=True)
        else:
            row.update(label='unmeasured',label_match=False,mechanism_class='unmeasured')
        for key,value in payload['escape_predictions'].items():row[key]=value
        rows.append(row)
    return payload,rows


def main():
    entries=json.loads(SNAPSHOT.read_text());parents=load_parents()
    assert len(entries)==256
    groups={i:[] for i in range(254)}
    errors=[]
    for entry in entries:
        ledger=entry['ledger'];idx=int(ledger['arm'].rsplit('-',1)[1]);groups[idx].append(entry)
        assert entry['log'] is not None and entry['progress'] and entry['result'] is not None
        assert not ledger.get('flags'),ledger['id']
        for forbidden in ('Traceback (most recent call last)','HTTP 403','AccessDenied'):
            assert forbidden not in entry['log'],(ledger['id'],forbidden)
        if ledger['status']=='failed':
            assert entry['exit_code']=='75' and entry['result']['error'].startswith('BudgetExhausted:')
            errors.append(dict(run=ledger['id'],cell_id=idx,error=entry['result']['error']))
        else:
            assert ledger['status']=='done' and entry['exit_code']=='0'
    assert all(groups.values())
    store=Store();store.progress(0.,dict(arms_audited=len(entries)))
    out=store.root/'shared/results/block1/n01e/review-j0271';out.mkdir(parents=True,exist_ok=True)
    rows=[]
    with ThreadPoolExecutor(max_workers=12) as pool:
        for number,(payload,records) in enumerate(pool.map(read_cell,[(i,g,parents[i]) for i,g in groups.items()]),1):
            rows.extend(records)
            (out/f"cell{payload['cell_id']:03d}.json").write_text(json.dumps(payload,allow_nan=False))
            if number%32==0:store.progress(number/254,dict(cells_read=number))
    frame=pd.DataFrame(rows)
    frame.to_csv(out/'cells.csv',index=False)
    summaries=[];counts=[]
    for factor in (10,100):
        g=frame[frame.horizon_factor==factor];known=g[g.available]
        recovered=int(known.label_match.sum());missing=int((~g.available).sum())
        unresolved=254-recovered
        summaries.append(dict(horizon_factor=factor,available=len(known),unmeasured=missing,
                              recovered=recovered,nonconverged=len(known)-recovered,
                              agreement_lower=score(recovered),agreement_upper=score(recovered+missing),
                              original_denominator=5625,resolved_only_denominator=5625-unresolved,
                              agreement_resolved_only=(5371+recovered)/(5625-unresolved)))
        for cls,n in Counter(g.mechanism_class).items():counts.append(dict(horizon_factor=factor,mechanism_class=cls,count=n))
    pd.DataFrame(summaries).to_csv(out/'horizon_summary.csv',index=False)
    pd.DataFrame(counts).to_csv(out/'class_counts.csv',index=False)
    region_table=frame.groupby(['horizon_factor','region','label','mechanism_class'],dropna=False).size().reset_index(name='count')
    region_table.to_csv(out/'region_labels.csv',index=False)
    incomplete=[dict(cell_id=i,latest_run=g[-1]['ledger']['id'],error=g[-1]['result'].get('error'),
                     checkpoints=g[-1]['iris_store']['checkpoints']) for i,g in groups.items()
                if not g[-1]['result']['metrics'].get('completed_cells')]
    h10=frame[frame.horizon_factor==10].set_index('cell_id');h100=frame[frame.horizon_factor==100].set_index('cell_id')
    late=list(h100.index[h100.label_match & ~h10.label_match & h10.available])
    reversals=list(h100.index[h10.label_match & h100.available & ~h100.label_match])
    assert not reversals,reversals
    report=dict(attempts=len(entries),statuses=dict(Counter(e['ledger']['status'] for e in entries)),
                unique_cells=254,complete_cells=254-len(incomplete),failures=errors,incomplete=incomplete,
                below_window_share=193/254,regions=dict(Counter(region(p) for p in parents)),
                horizon=summaries,class_counts=counts,late_recoveries=len(late),late_recovery_cells=late,
                convergence_reversals=reversals,tail_labels_reproduced=int(frame.available.sum()),
                original_agreement=score(0),raw_leaf_median_10H=float(np.median([g[-1]['result']['metrics']['label_agreement_large_10H'] for g in groups.values()])),
                raw_leaf_median_note='Partial one-cell lower bounds are not the pooled agreement; verdict unchanged.',
                controls=['r3780 passed','r3784 passed; dense output and checkpoint resume'],outcome=1,
                interpretation='Finite-horizon nonconvergence supports n13b. Scientific horizon coverage remains incomplete; budget failures are not divergent trajectories.')
    (out/'review.json').write_text(json.dumps(report,indent=2))
    (out/'snapshot.json').write_bytes(SNAPSHOT.read_bytes())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    lows=[score(0)]+[s['agreement_lower'] for s in summaries]
    highs=[score(0)]+[s['agreement_upper'] for s in summaries]
    axes[0].errorbar([0,1,2],lows,yerr=[np.zeros(3),np.array(highs)-lows],fmt='o',capsize=5,color='#0072B2')
    axes[0].axhline(.98,color='#D55E00',ls='--',label='10H target 0.98')
    axes[0].set(xticks=[0,1,2],xticklabels=['H (original)','10H','100H'],ylabel='Agreement (original 5625 cells)',ylim=(.95,.985))
    axes[0].legend(fontsize=8)
    classes=['below_window_slow_return','face_starvation','upper_edge_hysteresis_candidate','other','unmeasured']
    bottom=np.zeros(2)
    for cls,color,label in zip(classes,['#0072B2','#E69F00','#D55E00','#999999','#EEEEEE'],
                              ['Below-window return','Face starvation','Upper-edge candidate','Other (includes returns)','Unmeasured']):
        values=[sum(c['count'] for c in counts if c['mechanism_class']==cls and c['horizon_factor']==f) for f in (10,100)]
        axes[1].bar([0,1],values,bottom=bottom,color=color,label=label);bottom+=values
    axes[1].set(xticks=[0,1],xticklabels=['10H','100H'],ylabel='Original misses (254 cells)')
    axes[1].legend(fontsize=6,loc='upper left',bbox_to_anchor=(1.01,1))
    fig.suptitle('Large-start continuation: incomplete horizon coverage')
    fig.tight_layout()
    figs=store.root/'shared/figures';figs.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf'):fig.savefig(figs/f'n01e_review_{store.run}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    metrics=dict(label_agreement=summaries[1]['agreement_lower'],below_window_share=193/254,
                 label_agreement_large_10H=summaries[0]['agreement_lower'],label_agreement_large_100H=summaries[1]['agreement_lower'],
                 label_agreement_large_10H_upper=summaries[0]['agreement_upper'],label_agreement_large_100H_upper=summaries[1]['agreement_upper'],
                 complete_cells=254-len(incomplete),tail_labels_reproduced=report['tail_labels_reproduced'])
    known=frame[frame.available];state={k:float(known[k].max()) for k in STATE_KEYS}
    for path in (store.root/'shared').rglob('*'):
        if path.is_file():store.put(path)
    store.progress(1.,metrics);store.result(metrics,state,report=str(out.relative_to(store.root)))
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
