"""Remote-only reader after the ten arms and five controls have been collected.

Usage: bash sim/block08/launch.sh sim.block08.read --directory shared/results/block8
The caller supplies that directory from each arm's keep/block08/shared/results/block8.
Missing or unresolved data cannot produce a completed block.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .experiment import Store, write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path,required=True)
    args=parser.parse_args()
    rows={}; controls={}; provenance={}; sensitivity=[]
    for path in sorted(args.directory.glob('*.json')):
        obj=json.loads(path.read_text()); row=obj.get('row',{})
        if row.get('optimizer')=='population autograd':
            key=row['point']
            if key in controls:
                raise ValueError(f'Duplicate control {key}: select one run explicitly')
            controls[key]=row; continue
        if row.get('optimizer') not in ('sgd','adam') or row.get('smoke'):
            continue
        if row.get('step_scale',1.)!=1.:
            sensitivity.append(row); continue
        key=(row['optimizer'],row['point'],row['start_size'])
        if key in rows:
            raise ValueError(f'Duplicate trajectory {key}: select one run explicitly')
        rows[key]=row; provenance[str(key)]=str(path)
    points=('below','lower','center','upper','above')
    expected={(opt,point,size) for opt in ('sgd','adam') for point in points for size in (.001,1.)}
    if set(rows)!=expected or set(controls)!=set(points):
        raise RuntimeError(f'Missing trajectories {sorted(expected-set(rows))}; missing controls {set(points)-set(controls)}')
    if not all(r['control_pass']==1 for r in controls.values()):
        raise RuntimeError('A population control is off: neural readings do not yet count as qualified evidence')
    frame=pd.DataFrame(list(rows.values()))
    main_rows=frame[frame.start_size==.001]
    ratios=[]
    for (optimizer,size),group in frame.groupby(['optimizer','start_size']):
        a=group.set_index('point').oscillation_amplitude
        for outside in ('below','above'):
            ratios.append(dict(optimizer=optimizer,start_size=size,outside=outside,
                               ratio=float(a['center']/a[outside]) if a[outside]>0 else None,
                               denominator_zero=bool(a[outside]==0)))
        denom=float((a['below']+a['above'])/2)
        ratios.append(dict(optimizer=optimizer,start_size=size,outside='mean of below and above',
                           ratio=float(a['center']/denom) if denom>0 else None,denominator_zero=bool(denom==0)))
    metrics={f'label_agreement_{opt}':float(main_rows[main_rows.optimizer==opt].label_agreement.mean())
             for opt in ('sgd','adam')}
    metrics.update(label_agreement=float(main_rows.label_agreement.mean()),
                   oscillation_amplitude=float(rows['sgd','center',.001]['oscillation_amplitude']),
                   resolved_share=float(main_rows.label_resolved.mean()))
    store=Store(); out=store.root/'shared/results/block8'; out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/f'all_neural_{store.run}.csv',index=False)
    write_json(out/f'summary_{store.run}.json',dict(metrics=metrics,amplitude_ratios=ratios,provenance=provenance,
                                                  control_rows=controls,step_sensitivity_rows=sensitivity))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(7,2.8),sharey=True)
    for ax,optimizer in zip(axes,('sgd','adam')):
        for size,color in ((.001,'#0072B2'),(1.,'#D55E00')):
            g=frame[(frame.optimizer==optimizer)&(frame.start_size==size)].sort_values('alpha')
            ax.plot(g.alpha,g.oscillation_amplitude,'o-',c=color,label=f'Start {size:g}')
        ax.set(xscale='log',xlabel=r'Reward/policy rate $\alpha$',title=optimizer.upper())
        ax.axhline(.01,color='black',ls='--',lw=.7); ax.legend(fontsize=7)
    axes[0].set_ylabel(r'Tail range of $E_0$'); fig.tight_layout()
    figdir=store.root/'shared/figures'; figdir.mkdir(parents=True,exist_ok=True)
    for ext in ('png','pdf'):
        fig.savefig(figdir/f'block8_{store.run}.{ext}',dpi=200)
    section=store.root/'shared/results/sections'/f'block8_{store.run}.md'; section.parent.mkdir(parents=True,exist_ok=True)
    unresolved=main_rows[~main_rows.label_resolved]
    section.write_text(f'''# Block 8: neural policy and reward

Measured primary metrics: {json.dumps(metrics)}.
Measured center/outside E0 amplitude ratios: {json.dumps(ratios)}.
Data: results/block8/all_neural_{store.run}.csv and summary_{store.run}.json.
Figure: figures/block8_{store.run}.png and .pdf. All five population controls match n01.
SGD center amplitude >= .01: {metrics['oscillation_amplitude']>=.01}.
SGD label agreement >= .8: {metrics['label_agreement_sgd']>=.8}.
Unresolved primary cells: {len(unresolved)}. These have conservative scores and upper bounds,
and cannot establish convergence. No sampled operational cycle label proves a periodic orbit.
Adam uses the same raw learning-rate ratio; finite-step effects can move its edges.
Supplementary half-step rows available: {len(sensitivity)}; compare these before
attributing a changed window only to the neural kernel or optimizer.
If SGD has no selective window, continue with n08b using the saved empirical kernels.
Prior confidence was .65 for center amplitude and .60 for SGD agreement. A posterior
requires assessing noise and time-step sensitivity across these cells; this table alone
does not assign an unjustified posterior probability.
''')
    for path in (store.root/'shared').rglob('*'):
        if path.is_file(): store.put(path)
    if len(unresolved):
        raise RuntimeError('Measured partial summary saved; extend unresolved cells before closing block 8')
    store.progress(1.,metrics)
    store.result(metrics,dict(amplitude_ratios=ratios,controls_pass=True))


if __name__=='__main__':
    main()
