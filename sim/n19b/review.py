"""Audit raw prompt units and render R8 tables/figure on a compute host only."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import quote
import numpy as np
from scipy.stats import norm
from .crossover import KEYS, stats, summarize
from . import legacy_n19 as old

ROOT = Path(__file__).with_name('review_sources')


def fetch(store, name, dest):
    # CPU pool has GCP credentials. No credential files or tokens are printed.
    token_req = Request('http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token', headers={'Metadata-Flavor':'Google'})
    with urlopen(token_req, timeout=30) as f:
        token = json.load(f)['access_token']
    bucket, prefix = store.removeprefix('gs://').split('/',1)
    obj = prefix.rstrip('/')+'/keep/run/'+name
    url = 'https://storage.googleapis.com/storage/v1/b/'+bucket+'/o/'+quote(obj,safe='')+'?alt=media'
    with urlopen(Request(url, headers={'Authorization':'Bearer '+token}),timeout=120) as f:
        data=f.read()
    dest.write_bytes(data)
    return data


def save_csv(path, rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def table(lines, header, rows):
    lines += ['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']
    lines.extend('| '+' | '.join(map(str,r))+' |' for r in rows)
    lines.append('')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runs',nargs='+',required=True);args=ap.parse_args()
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True,parents=True)
    old.progress(out,0.,phase='load')
    audits=[];allrows=[];controls=[];attrib=[];crossfit=[];bayes=[];strata=[]
    for index,run in enumerate(args.runs):
        source=ROOT/run
        result=json.loads((source/'result.json').read_text())
        view=result['state']['criterion']
        store=json.loads((source/'iris_store.json').read_text())['store']
        dest=out/run;dest.mkdir(exist_ok=True)
        def get(name):
            return fetch(store,name,dest/name).decode()
        inputs=json.loads(get('frozen-inputs.json')); syn=np.array(json.loads(get('synthetic-counts.json')))
        W=np.array(inputs['counts']); assert W.shape==(282,6,6)
        assert np.array_equal(W+W.swapaxes(-1,-2),syn+syn.swapaxes(-1,-2))
        computed={}
        max_error=0.
        for phase,ws in [('control',syn),('observed',W)]:
            raw=json.loads(get(phase+'-per-prompt.json'))
            xs=stats(ws)
            assert len(raw)==282*4
            for r in raw:
                assert np.allclose(xs[r['index']],r['observed'],rtol=0,atol=1e-12)
                assert np.allclose(np.array(r['raw'])+r['bias'],r['corrected'],rtol=0,atol=1e-12)
            re=summarize(raw)
            recorded=list(csv.DictReader(io.StringIO(get(phase+'-summary.csv'))))
            assert len(recorded)==len(re)
            for a,b in zip(re,recorded):
                for k in ('observed','null','excess','ci_low','ci_high','null_mc_se'):
                    error=abs(a[k]-float(b[k])); max_error=max(max_error,error)
                    assert error<1e-12,(run,k,a,b)
            computed[phase]=re
        cindex={(r['strength'],r['counts'],r['estimator'],r['metric']):r for r in computed['control']}
        selected=tuple(result['state']['selected_null'])
        assert selected==('light','full','corrected')
        assert all(cindex[selected+(k,)]['contains_zero'] for k in ['no_weak_cw','no_strict_cw'])
        for r in computed['observed']:
            key=tuple(r[k] for k in ('strength','counts','estimator','metric'))
            r.update(run=run,criterion=view,control_pass=cindex[key]['contains_zero'],
                     reportable=r['counts']=='full' and cindex[key]['contains_zero'])
            allrows.append(r)
        for r in computed['control']:
            controls.append(dict(run=run,criterion=view,**r))
        for a in csv.DictReader(io.StringIO(get('attribution.csv'))):
            for k in a:
                if k!='metric': a[k]=float(a[k])
            assert abs(sum(a[k] for k in ('missing_comparison_effect','count_effect','strength_effect','bias_correction_effect'))-a['total'])<1e-12
            attrib.append(dict(run=run,criterion=view,**a))
        cr=json.loads(get('crossfit-reference.json'))['summary']
        crossfit.append(dict(criterion=view,run='r7161',value=cr['m_cross_curl_share'],low=cr['m_cross_curl_share_ci'][0],high=cr['m_cross_curl_share_ci'][1],null=cr['m_cross_curl_share_null'],prompts=cr['m_cross_curl_prompts']))
        missing=json.loads(get('missing-comparisons.json'))
        audits.append(dict(run=run,criterion=view,prompts=282,missing_prompts=len(missing),control_pass=1,
                           max_error=max_error,unit='282 prompts, both winner definitions; no averaging across arms'))
        # Explicit approximate Bayesian sensitivity, not a significance test or preregistered posterior.
        raw=json.loads((dest/'observed-per-prompt.json').read_text())
        rr=sorted([r for r in raw if (r['strength'],r['counts'])==('light','full')],key=lambda r:r['index'])
        complete=((W+W.swapaxes(-1,-2)>0) | np.eye(6,dtype=bool)).all((1,2))
        for group,mask in [('complete',complete),('incomplete',~complete)]:
            for j,metric in enumerate(KEYS):
                ids=np.flatnonzero(mask)
                if not len(ids): continue
                x=np.array([rr[i]['observed'][j] for i in ids])
                q=np.array([rr[i]['corrected'][j] for i in ids])
                e=x-q
                rng=np.random.default_rng(1919)
                band=np.quantile(rng.choice(e,(4000,len(e))).mean(1),[.025,.975])
                strata.append(dict(run=run,criterion=view,stratum=group,metric=metric,prompts=len(e),
                                   observed=float(x.mean()),null=float(q.mean()),excess=float(e.mean()),
                                   ci_low=float(band[0]),ci_high=float(band[1])))
        for metric in ['no_strict_cw','no_weak_cw','has_cycle']:
            j=KEYS.index(metric); e=np.array([r['observed'][j]-r['corrected'][j] for r in rr])
            # Prompt variation already contains simulation variation; do not add it twice.
            se=float(e.std(ddof=1)/np.sqrt(len(e)))
            for prior_sd in [.02,.05]:
                post_var=1/(1/prior_sd**2+1/se**2)
                mean=float(post_var*e.mean()/se**2); sd=float(np.sqrt(post_var))
                bayes.append(dict(run=run,criterion=view,metric=metric,prior_mean=0.,prior_sd=prior_sd,
                                  likelihood_mean=float(e.mean()),likelihood_se=se,posterior_mean=mean,posterior_sd=sd,
                                  probability_positive=float(norm.sf((0-mean)/sd)),probability_at_least_2pp=float(norm.sf((.02-mean)/sd))))
        old.progress(out,(index+1)/len(args.runs)*.8,phase='audited',run=run)
    save_csv(out/'all-prevalence.csv',allrows);save_csv(out/'all-controls.csv',controls)
    save_csv(out/'attribution.csv',attrib);save_csv(out/'crossfit.csv',crossfit);save_csv(out/'bayesian-sensitivity.csv',bayes);save_csv(out/'graph-support-sensitivity.csv',strata)
    old.write(out/'raw-unit-audit.json',audits)
    style=next((a for a in audits if a['criterion']=='style'),None)
    score=dict(prediction='p19b1',value=style['control_pass'] if style else None,
               verdict='held' if style and style['control_pass']==1 else 'pending',
               evidence_run=style['run'] if style else None,unit='282 style prompts; both winner definitions',
               rule='A count-conserving candidate has synthetic BT excess 95% prompt-bootstrap intervals containing zero for both winner definitions',
               note='Recomputed from saved per-prompt control draws, not max or median of unequal arm summaries.')
    old.write(out/'prediction-score.json',score)
    chosen=[r for r in allrows if (r['strength'],r['counts'],r['estimator'])==('light','full','corrected')]
    lines=['## R8 null reconciliation — n19b owner review','',
           '**Status:** '+('Complete for three criterion-specific null crossovers.' if style else 'Partial: style crossover pending.')+' R8 dynamics and criteria-as-voters are outside this node.', '',
           '**Measured:** All listed repaired runs passed their synthetic-BT winner controls. Their raw prompt records, control bands and saved integer counts were independently recomputed in this review.', '',
           '| Criterion | Run | Missing-pair prompts / 282 |','| --- | --- | --- |']
    lines += [f"| {a['criterion']} | {a['run']} | {a['missing_prompts']} |" for a in audits]+['']
    lines += ['The original r7208/r7209/r7210 attempts failed an unjustified complete-graph assertion before producing scientific results. r7440/r7441 replace coherence/alignment; the style run listed here replaces r7208. Earlier n19 nulls used directed wins as sample counts; those estimates remain invalid.', '',
              '**Measured null-gap decomposition (percentage points, no strict winner):**','']
    table(lines,['Criterion','Legacy null','Count correction','Ridge change','Remove bias correction','r7161-style raw null'],[
        [a['criterion']]+[f"{100*a[k]:.3f}" for k in ['legacy_n19','count_effect','strength_effect','bias_correction_effect','j0243_raw']]
        for a in attrib if a['metric']=='no_strict_cw'])
    lines += ['The decomposition follows counts, then ridge, then bias correction; interactions can be inspected in all-prevalence.csv. Two samplers agree exactly at the same counts and strengths. Recorded-vote tie handling, detailed-vote matching, and sampler dispersion contribute zero to this strict-winner gap. Both nulls use independent binomial votes; this does not establish independence of human votes.', '',
              '**Measured selected estimates:** light ridge 0.01, full pair counts, bias corrected. Prevalence percentages; excess and 95% prompt-bootstrap bands are percentage points.','']
    table(lines,['Criterion','Statistic','Observed %','Null %','Excess [95% band]'],[
        [r['criterion'],r['metric'],f"{100*r['observed']:.2f}",f"{100*r['null']:.2f}",f"{100*r['excess']:.2f} [{100*r['ci_low']:.2f}, {100*r['ci_high']:.2f}]"]
        for r in chosen if r['metric'] in ['no_strict_cw','no_weak_cw','has_cycle','top_cycle']])
    lines += ['All other estimates, including triangles, legacy weak-winner definition, every ridge/count crossing and raw nulls, are in all-prevalence.csv. graph-support-sensitivity.csv splits complete and incomplete comparison graphs without changing the primary 282-prompt denominator. Qualification is metric specific. On incomplete graphs, no verified winner is not proof of a cycle. Legacy n19 weak winners treated absent comparisons as ties; this alternative is retained explicitly.', '',
              '**Existing measured cross-fitted curl, r7161 (unchanged):**','']
    table(lines,['Criterion','Curl share [95% band]','BT-null','Valid prompts'],[
        [c['criterion'],f"{c['value']:.5f} [{c['low']:.5f}, {c['high']:.5f}]",f"{c['null']:.6f}",c['prompts']] for c in crossfit])
    lines += ['Kappa here uses n19’s unweighted complete graph with absent edges neutral; r7161 uses a weighted observed graph. Their magnitudes must not be equated. Positive cross-fitted curl indicates a cyclic component of the measured logits; it does not establish excess absence of Condorcet winners.', '',
              '**Uncertainty and confidence:** the pre-run prior was about 90% that the count correction materially explains the discrepancy. Paired crossed implementations and effects far above Monte Carlo error now give over 99% confidence in this code mechanism. Calibration uses one fixed synthetic dataset (seed 7), not repeated independent validation datasets; its bands do not guarantee universal calibration. For small prevalence effects, bayesian-sensitivity.csv records an explicit approximate normal-likelihood update using prompt SEs and zero-centered normal priors with SD 2 and 5 percentage points. These are sensitivity calculations, not preregistered posteriors; no pooling across dependent criteria is performed. Exact null Monte Carlo SEs are in all-prevalence.csv.', '',
              '**Prediction:** '+score['verdict']+' for p19b1, from raw style control prompt units. prediction-score.json is the scoring correction for assembly; do not retain the stale pending-audit arm aggregation.', '',
              '**Next branch:** n93 once the style gap and control are included; this node does not establish campaign readiness.', '',
              'Sources: all-prevalence.csv, all-controls.csv, attribution.csv, crossfit.csv, raw-unit-audit.json, prediction-score.json. Figure: n19b-reconciliation.png and .pdf.']
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    colors={'style':'#0072B2','coherence':'#D55E00','alignment':'#009E73'}
    for a in attrib:
        if a['metric']=='no_strict_cw':
            axs[0].plot(range(4),100*np.array([a['legacy_n19'],a['repaired_counts'],a['crossed_strength'],a['j0243_raw']]),'o-',color=colors[a['criterion']],label=a['criterion'])
    axs[0].set_xticks(range(4),['Legacy','Full counts','Light ridge','Raw null'],rotation=20)
    axs[0].set_ylabel('No strict winner: null prevalence (%)');axs[0].legend(frameon=False)
    metrics=['no_strict_cw','no_weak_cw','has_cycle']
    views=[v for v in colors if any(a['criterion']==v for a in audits)]
    for i,v in enumerate(views):
        for j,k in enumerate(metrics):
            r=next(r for r in chosen if r['criterion']==v and r['metric']==k)
            axs[1].errorbar(j+(i-1)*.15,100*r['excess'],yerr=[[100*(r['excess']-r['ci_low'])],[100*(r['ci_high']-r['excess'])]],fmt='o',color=colors[v],capsize=2)
        c=next(c for c in crossfit if c['criterion']==v)
        axs[2].errorbar(i,c['value'],yerr=[[c['value']-c['low']],[c['high']-c['value']]],fmt='o',color=colors[v],capsize=3)
    axs[1].axhline(0,color='.6',lw=1);axs[1].set_xticks(range(3),['No strict\nwinner','No verified\nweak winner','Any cycle'])
    axs[1].set_ylabel('Observed − corrected null (pp)')
    axs[2].axhline(0,color='.6',lw=1);axs[2].set_xticks(range(len(views)),views,rotation=20);axs[2].set_ylabel('Split-half curl share (r7161)')
    for ax in axs: ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'n19b-reconciliation.png',dpi=180);fig.savefig(out/'n19b-reconciliation.pdf');plt.close(fig)
    old.write(out/'result.json',dict(metrics=dict(control_pass=score['value'],audited_criteria=len(audits),raw_unit_audit_pass=1),state=dict(exploitability_E0=None,regularized_gap_Etau=None,max_real_eigenvalue=None,oscillation_amplitude=None,cyclic_share_kappa=None),cost=0.,tracking_url=None))
    old.progress(out,1.,raw_unit_audit_pass=1)
    print(json.dumps(dict(prediction=score,audits=audits)),flush=True)

if __name__=='__main__':main()
