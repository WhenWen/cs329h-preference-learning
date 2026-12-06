"""Read completed n18b arms, verify contracts, render tables on CPU hosts."""
import json
import os
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    out=Path(os.environ['LOOP_RUN_DIR']); dest=out/'results'/'18b'/'review-j0260'
    dest.mkdir(parents=True,exist_ok=True)
    rows=json.load(open('data/n18b-review/inputs.json'))
    tables=[]; checks=[]; mixtures=[]; provenance=[]
    for row in rows:
        ledger=row['ledger']; rid=ledger['id']; result=row['result']; a=row['analysis']; aud=row['audit']
        m=result['metrics']; control=ledger.get('expected') is not None
        progress=row['progress']; failure=[]
        if ledger['status']!='done' or ledger.get('flags'):failure.append('status_or_flags')
        if m!=ledger['metrics']:failure.append('ledger_result_metrics_differ')
        if not progress or progress[-1]['fraction']!=1:failure.append('incomplete_progress')
        if any(p['fraction']>q['fraction'] for p,q in zip(progress,progress[1:])):failure.append('nonmonotonic_progress')
        if re.search(r'Traceback|HTTP(?:Error)?[^\n]*\b403\b|No such file|AccessDenied',row['log']):failure.append('log_error')
        gain=a['heterogeneity_gain']-np.mean(a['random_split_draws'])
        if not np.isclose(gain,m['heterogeneity_gain'],atol=1e-12):failure.append('gain_reconstruction')
        boot=np.asarray(a['bootstrap_draws'])
        if not np.isclose(boot.std(ddof=1),m['bootstrap_standard_error'],atol=1e-12):failure.append('bootstrap_reconstruction')
        w=np.asarray([g['votes'] for g in a['groups']]); g=np.asarray([g['heterogeneity_gain'] for g in a['groups']])
        if not np.isclose(w@g/w.sum(),a['heterogeneity_gain'],atol=1e-12):failure.append('group_weighted_gain')
        if a['random_split_blocks']!=m['annotators'] or a['random_split_block']!='perm_block':failure.append('wrong_randomization_unit')
        if control:
            ex=ledger['expected']; good=abs(m[ex['metric']]-ex['value'])<=ex['tolerance']
            if not good:failure.append('control_off')
        for key in ['summary_error','decision_error']:
            if key in a['pooled']:failure.append(key)
        checks.append({'run':rid,'failures':failure,'bootstrap_replicates':len(boot),
                       'bootstrap_group_skips':a['bootstrap_group_skips'],
                       'random_splits':len(a['random_split_draws']),'control':control})
        t={'run':rid,'arm':ledger['arm'],'status':ledger['status'],'flags':json.dumps(ledger.get('flags',[])),
           'control':control,'min_votes':a['min_votes'],**m,
           'bootstrap_group_skips':a['bootstrap_group_skips'],
           'supported_votes':int(w.sum()),'supported_vote_fraction':float(w.sum()/m['test_votes']),
           'pooled_kappa_excess':a['pooled'].get('kappa_excess'),
           'pooled_triads':a['pooled'].get('intransitive_triad_share'),
           'unsupported_groups':m['k']-m['supported_groups']}
        tables.append(t)
        provenance.append({'run':rid,'commit':ledger['commit'],'source':aud['source'],'versions':aud.get('versions'),
                           'split':aud['split'],'spectral':aud['spectral']})
        if row['mixture']:
            f=row['mixture']; fits=f['fits']; best=min((x for x in fits if x['converged']),key=lambda x:x['loss'])
            if not(best['gradient_norm']<1e-6 and best['relative_change']<1e-10):failure.append('unconverged_best')
            diff=np.asarray(f['heldout_loss_differences_by_annotator']); count=np.asarray(f['heldout_votes_by_annotator'])
            point=diff.sum()/count.sum()
            if not np.isclose(point,m['mixture_test_gain'],atol=1e-12):failure.append('mixture_loss_reconstruction')
            # Paired annotator bootstrap of test losses, fixed fitted models.
            rng=np.random.default_rng(0); draws=[]
            for _ in range(32):
                weight=rng.poisson(1,(128,len(diff)))
                numerator=weight@diff; denominator=weight@count
                draws.extend((numerator[denominator>0]/denominator[denominator>0]).tolist())
            se=float(np.std(draws,ddof=1)); lo,hi=np.quantile(draws,[.025,.975])
            # Weak zero-centered prior on predictive improvement, sd .01 nats/vote.
            pv=1/(1/.01**2+1/max(se**2,1e-24)); pm=pv*point/max(se**2,1e-24)
            mixtures.append({'run':rid,'dataset':m['dataset'],'k':m['k'],'control':control,'gain':point,
                'ci_low':float(lo),'ci_high':float(hi),'bootstrap_se':se,'bootstrap_replicates':len(draws),
                'posterior_above_003':float(ndtr((pm-.003)/np.sqrt(pv))),
                'train_loss_range_across_starts':float(np.ptp([z['loss'] for z in fits])),
                'converged_starts':sum(z['converged'] for z in fits),'starts':len(fits),
                'best_gradient_norm':best['gradient_norm'],'best_relative_change':best['relative_change']})
        with (out/'progress.jsonl').open('a') as stream:
            stream.write(json.dumps({'fraction':.7*len(tables)/len(rows),'metrics':{'arms_checked':len(tables)}})+'\n')
    table=pd.DataFrame(tables); mt=pd.DataFrame(mixtures)
    table.to_csv(dest/'all-arms.csv',index=False); mt.to_csv(dest/'mixture-heldout-bootstrap.csv',index=False)
    (dest/'checks.json').write_text(json.dumps(checks,indent=2))
    (dest/'provenance.json').write_text(json.dumps(provenance,indent=2))
    primary=table[(~table.control)&(table.min_votes==25)]
    real=table[~table.control]
    summary={'arms':len(table),'primary_cells':len(primary),'sensitivity_cells':len(real)-len(primary),
        'controls':int(table.control.sum()),'failed_checks':sum(bool(c['failures']) for c in checks),
        'positive_primary_point_estimates':int((primary.heterogeneity_gain>0).sum()),
        'positive_primary_interval_lower_bounds':int((primary.heterogeneity_gain_vs_random_ci_low>0).sum()),
        'primary_max_gain':float(primary.heterogeneity_gain.max()),
        'primary_max_run':primary.loc[primary.heterogeneity_gain.idxmax(),'run'],
        'control_passes':sum(c['control'] and not c['failures'] for c in checks),
        'total_accelerator_hours':sum(r['result']['cost'] for r in rows),
        'mixture_uncertainty_note':'4096 paired Poisson annotator bootstrap draws; fixed training fits and test contexts; no refitting. Working prior N(0,0.01^2) on predictive gain; not a posterior on cyclicity.',
        'cyclicity_uncertainty_note':'Original 256 context bootstrap draws and 200 random splits, conditional on learned clusters. One split/seed; no between-seed variability estimate; k settings are dependent.'}
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,2,figsize=(8,5.5))
    for ax,name in zip(axes.ravel(),['summarize','axis','multipref','prism']):
        for rep,color,marker,offset in [('exact','#0072B2','o',-.07),('model-pair','#D55E00','s',.07)]:
            d=primary[(primary.dataset==name)&(primary.representation==rep)].sort_values('k')
            if d.empty:continue
            y=d.heterogeneity_gain
            ax.errorbar(d.k+offset,y,yerr=[y-d.heterogeneity_gain_vs_random_ci_low,d.heterogeneity_gain_vs_random_ci_high-y],fmt=marker+'-',color=color,ms=4,capsize=2,lw=1,label=rep+' (25 votes)')
        d=real[(real.dataset==name)&(real.min_votes==10)].sort_values('k')
        if not d.empty:
            y=d.heterogeneity_gain
            ax.errorbar(d.k+.18,y,yerr=[y-d.heterogeneity_gain_vs_random_ci_low,d.heterogeneity_gain_vs_random_ci_high-y],fmt='^--',color='#009E73',ms=4,capsize=2,lw=1,label='model-pair (10 votes)')
        ax.axhline(0,color='.3',ls=':',lw=.8);ax.set_title(name);ax.set_xticks([2,3,4,5]);ax.set_xlabel('Number of clusters k');ax.set_ylabel('Cyclic share gain beyond random splits');ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(dest/f'latent-cyclicity.{ext}',dpi=220)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(8,5.3))
    for ax,name in zip(axes.ravel(),['summarize','axis','multipref','prism']):
        d=mt[(~mt.control)&(mt.dataset==name)].sort_values('k');y=d.gain
        ax.errorbar(d.k,y,yerr=[y-d.ci_low,d.ci_high-y],fmt='o-',color='#0072B2',capsize=3,lw=1)
        ax.axhline(0,color='.3',ls=':',lw=.8);ax.set_title(name);ax.set_xticks([2,3,4,5]);ax.set_xlabel('Mixture components k');ax.set_ylabel('Held-out log-loss improvement\n(nats per vote)')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(dest/f'latent-mixture.{ext}',dpi=220)
    plt.close(fig)
    if summary['failed_checks']:raise RuntimeError('Contract or reconstruction check failed; inspect checks.json')
    result={'metrics':summary,'state':{},'cost':0.,'tracking_url':None}
    (out/'result.json').write_text(json.dumps(result,indent=2))
    with (out/'progress.jsonl').open('a') as f:f.write(json.dumps({'fraction':1,'metrics':summary})+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    print(mt.to_string(index=False),flush=True)

if __name__=='__main__':main()
