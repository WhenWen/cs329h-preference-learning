"""Read the completed bootstrap panels without waiting for independent inference."""
import csv,json,os,unittest
from pathlib import Path
import numpy as np
from sim.n22.robustness import write_result,progress
from sim.n22.test_robustness import Controls

def main():
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Controls))
    if not result.wasSuccessful():raise RuntimeError('q0070/control test failed')
    progress(out,.1,{'control_pass':1})
    reports=json.loads(Path('sim/n22/early-input.json').read_text());rows=[]
    for b in reports:
        g=b['group'];s=b['summaries'][0];missing=len(b['missing_ids']);count=s['no_winner_count'];fraction=s['robust_005_among_no_winner']
        robust=round(fraction*count) if fraction is not None else 0
        lower=robust/(count+missing) if count+missing else None
        upper=(robust+missing)/(count+missing) if count+missing else None
        rows.append(dict(run=b['run'],judge=g['judge'],mode=g['mode'],dataset=g['dataset'],observed=s['items'],missing=missing,
                         share_no_condorcet=s['share_no_condorcet'],no_condorcet_ci95=s['no_condorcet_ci95'],
                         no_condorcet_question_cluster_ci95=s.get('no_condorcet_question_cluster_ci95'),
                         share_no_weak_condorcet=s['share_no_weak_condorcet'],share_actual_cycle=s['share_any_cycle'],
                         robust_005=fraction,robust_002=s['robust_002_among_no_winner'],conservative_005=s['conservative_005_among_no_winner'],
                         robust_005_lower=lower,robust_005_upper=upper,missing_ids=b['missing_ids']))
    mt=[r for r in rows if r['dataset']=='mt'];defined=[r for r in mt if r['robust_005'] is not None]
    median=float(np.median([r['robust_005'] for r in defined]));bounds=[float(np.median([r[k] for r in defined])) for k in ['robust_005_lower','robust_005_upper']]
    conservative=float(np.median([r['conservative_005'] for r in defined]))
    control=next(r for r in mt if r['judge']=='Qwen/Qwen3.5-0.8B' and r['mode']=='off')
    if control['share_no_condorcet']!=.43125:raise RuntimeError('Real data control mismatch')
    summary=dict(bootstrap_panels=len(rows),mt_panels=len(mt),incomplete_panels=sum(r['missing']>0 for r in rows),
                 median_observed_robust_005=median,full_panel_median_identification_interval=bounds,
                 median_conservative_005=conservative,p22b_identified_holds=bounds[0]>=.3,p22b_identified_fails=bounds[1]<.3,
                 q0070_control_pass=1,trace_prediction_unscored=True,precision_prediction_unscored=True)
    (out/'early-summary.json').write_text(json.dumps(summary,indent=2))
    (out/'bootstrap-table.json').write_text(json.dumps(rows,indent=2))
    with (out/'bootstrap-table.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,8));y=np.arange(len(mt));v=np.array([r['share_no_condorcet'] for r in mt]);ci=np.array([r['no_condorcet_ci95'] for r in mt])
    ax.errorbar(v,y,xerr=np.maximum(0,np.array([v-ci[:,0],ci[:,1]-v])),fmt='o',color='#0072B2',capsize=2)
    ax.set_yticks(y,[r['judge'].split('/')[-1]+' '+r['mode']+(' *' if r['missing'] else '') for r in mt],fontsize=8)
    ax.set_xlabel('No strict Condorcet winner: share and 95% prompt bootstrap CI')
    ax.set_title('MT-Bench judge panels (* incomplete; intervals conditional on observed prompts)',fontsize=9);fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'n22-bootstrap-early.{ext}',dpi=180)
    write_result(out,dict(early_median_observed_robust_005=median,early_full_panel_median_lower=bounds[0],early_full_panel_median_upper=bounds[1],
                          q0070_control_pass=1,bootstrap_panels=len(rows)),dict(note='Early static read; final predictions remain unscored; q0070 CPU reconstruction control passed'))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
