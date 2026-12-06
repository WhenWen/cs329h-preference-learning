"""Pool unique n01e observations on a compute host; never rerun dynamics."""
import argparse
import json
from collections import Counter
from pathlib import Path
import pandas as pd
from sim.n01e.experiment import Store, load_parents, score, region, STATE_KEYS


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-dir',type=Path,required=True)
    args=parser.parse_args()
    parents=load_parents(); found={}
    for path in args.input_dir.rglob('cell*_*.json'):
        obj=json.loads(path.read_text())
        if 'parent_review' not in obj:
            continue
        idx=obj['cell_id']
        assert 0<=idx<254 and obj['parent_review']=='r3279'
        for k in ('n','c','tau','alpha','lam','horizon','source_run'):
            assert obj['parent'][k]==parents[idx][k], (idx,k)
        # A retry can add observations; accept only consistent complete copies.
        if idx in found:
            for factor,obs in found[idx]['observations'].items():
                if factor in obj['observations']:
                    assert obs==obj['observations'][factor], (idx,factor,'inconsistent duplicate')
            if len(obj['observations'])<=len(found[idx]['observations']):
                continue
        found[idx]=obj
    assert set(found)==set(range(254)), ('missing cells',sorted(set(range(254))-set(found)))
    assert all(set(obj['observations'])=={'10','100'} for obj in found.values()), 'incomplete horizons; resume arms'
    store=Store(); out=store.root/'shared/results/block1/n01e';out.mkdir(parents=True,exist_ok=True)
    metrics=dict(below_window_share=sum(region(r)=='below_window' for r in parents)/254,
                 label_agreement_large_original=score(0), original_denominator=5625,
                 original_misses=254, completed_cells=254)
    rows=[]; counts=[]
    for factor in (10,100):
        observations=[found[i]['observations'][str(factor)] for i in range(254)]
        recovered=sum(obs['label_match'] for obs in observations)
        unresolved=254-recovered
        metrics[f'label_agreement_large_{factor}H']=score(recovered)
        metrics[f'recovered_large_{factor}H']=recovered
        metrics[f'unresolved_large_{factor}H']=unresolved
        metrics[f'resolved_only_denominator_{factor}H']=5625-unresolved
        metrics[f'label_agreement_large_resolved_only_{factor}H']=(5371+recovered)/(5625-unresolved)
        classes=Counter(obs['mechanism_class'] for obs in observations)
        for cls,count in classes.items():
            counts.append(dict(horizon_factor=factor,mechanism_class=cls,count=count))
            metrics[f'class_{cls}_{factor}H']=count
        for i,obs in enumerate(observations):
            rows.append(dict(cell_id=i,source_run=parents[i]['source_run'],
                             **{k:parents[i][k] for k in ('n','c','tau','alpha','lam')},
                             region=region(parents[i]),**obs))
    frame=pd.DataFrame(rows)
    frame.to_csv(out/f'continuation_cells_{store.run}.csv',index=False)
    pd.DataFrame(counts).to_csv(out/f'class_counts_{store.run}.csv',index=False)
    metrics['label_agreement']=metrics['label_agreement_large_100H']
    state={k:float(frame[k].max()) for k in STATE_KEYS}
    state['aggregation']='Maximum across 10H and 100H measurements; full per-cell state in CSV.'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),sharey=True)
    for ax,factor in zip(axes,(10,100)):
        subset=frame[frame.horizon_factor==factor]
        for cls,color,marker in [('below_window_slow_return','#0072B2','o'),
                                 ('face_starvation','#E69F00','s'),
                                 ('upper_edge_hysteresis_candidate','#D55E00','^'),
                                 ('other','#999999','x')]:
            g=subset[subset.mechanism_class==cls]
            ax.scatter(g.alpha,g.min_policy_final,s=13,c=color,marker=marker,label=cls.replace('_',' '))
        ax.set(xscale='log',yscale='log',xlabel='Relative reward speed alpha',title=f'{factor}H: {score(int(subset.label_match.sum())):.4f} agreement')
    axes[0].set_ylabel('Final minimum response probability')
    axes[1].legend(fontsize=6,loc='best');fig.tight_layout()
    figs=store.root/'shared/figures';figs.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf'):fig.savefig(figs/f'n01e_large_start_{store.run}.{ext}',dpi=220)
    plt.close(fig)
    (out/f'metrics_{store.run}.json').write_text(json.dumps(dict(metrics=metrics,state=state),indent=2))
    text=(f'# N01e large-start follow-up\n\nMeasured: original agreement {score(0):.8f}; '
          f'10H {metrics["label_agreement_large_10H"]:.8f}; 100H {metrics["label_agreement_large_100H"]:.8f}. '
          f'All use 5625 original large-start cells; only 254 misses continued.\n\n'
          f'Measured parent geometry: below-window share {metrics["below_window_share"]:.8f} (193/254). '
          'This misses the literal 0.9 prediction. Finite-horizon nonconvergence does not establish a global attractor. '
          'Resolved-only scores exclude every remaining globally unresolved cell and are optimistic; use strict scores for decisions.\n')
    (out/f'SUMMARY_{store.run}.md').write_text(text)
    for path in (store.root/'shared').rglob('*'):
        if path.is_file():store.put(path)
    store.progress(1.,metrics);store.result(metrics,state)

if __name__=='__main__':main()
