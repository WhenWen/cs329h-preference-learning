"""Read four complete production arms and their known-target control on CPU.

Each input directory must contain the fetched keep/run artifacts. This reader
does not infer methods from directory names or score incomplete panels.
"""
import argparse,csv,json,os
from pathlib import Path
import numpy as np

def load(path):
    return json.loads(path.read_text())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--control',type=Path,required=True)
    keys=['ipo-onpolicy','ipo-average','dpo-onpolicy','dpo-average']
    for key in keys:ap.add_argument('--'+key,type=Path,required=True)
    args=ap.parse_args();out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    control=load(args.control/'result.json')
    if control['metrics']['control_target_l1']>1e-6 or not control['config']['control']:
        raise RuntimeError('The known-target shared-policy control did not pass')
    rows=[];prompts=[];results=[];panel=None;source=None
    for key in keys:
        path=getattr(args,key.replace('-','_'));r=load(path/'result.json');p=load(path/'per-prompt.json')
        alg,sampler=key.split('-');cfg=r['config']
        assert cfg['algorithm']==alg and cfg['sampling']==sampler and not cfg['control'] and not cfg['check']
        assert cfg['steps']==2000 and cfg['seed']==0 and r['tracking_url']
        ids=[(v['id'],v['judge'],v['stratum']) for v in p]
        if panel is None:panel=ids;source=cfg['source_hash']
        assert ids==panel and source==cfg['source_hash'] and len(p)==r['metrics']['panel_size']
        assert 18<=sum(v['stratum']=='cyclic' for v in p)<=50 and sum(v['stratum']=='control' for v in p)==50
        observed={'converged':'stable','oscillating':'unstable','unresolved':'unresolved'}
        agree=np.array([observed[v['neural_label']]==v['tabular_predicted_label'] and v['neural_label']!='unresolved' for v in p],bool)
        assert list(agree)==[v['agreement'] for v in p]
        assert abs(agree.mean()-r['metrics']['neural_tabular_label_agreement'])<1e-12
        stability=r['state']['network_stability'];weak=np.array([v['cross_within_ntk_ratio']<.1 for v in p])
        row={'configuration':key,**r['metrics'],'weak_coupling_prompts':int(weak.sum()),'weak_coupling_agreement':float(agree[weak].mean()) if weak.any() else None,'neural_policy_oscillation_share':float(np.mean([v['neural_label']=='oscillating' for v in p])),'neural_policy_convergence_share':float(np.mean([v['neural_label']=='converged' for v in p])),'cyclic_neural_oscillation_share':float(np.mean([v['neural_label']=='oscillating' for v in p if v['stratum']=='cyclic'])),'mean_policy_amplitude':float(np.mean([v['policy_amplitude'] for v in p])),'mean_average_amplitude':float(np.mean([v['average_amplitude'] for v in p])),'network_predicted_label':r['state']['network_global_predicted_label'],'network_onpolicy_spectral_radius':stability['onpolicy_spectral_radius'],'network_average_slow_max_real_eigenvalue':stability['average_slow_max_real_eigenvalue'],'tracking_url':r['tracking_url']}
        rows.append(row);results.append(r);prompts.extend({'configuration':key,**v} for v in p)
        with (out/'progress.jsonl').open('a') as f:f.write(json.dumps({'fraction':len(rows)/4,'metrics':{'configurations_read':len(rows)}})+'\n')
    assert control['config']['source_hash']==source
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (out/'configurations.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    (out/'per-prompt.json').write_text(json.dumps(prompts,indent=2))
    fields=[k for k,v in prompts[0].items() if not isinstance(v,dict)]
    with (out/'per-prompt.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(prompts)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(14,6))
    for col,key in enumerate(keys):
        ps=[v for v in prompts if v['configuration']==key]
        for stratum,color in [('cyclic','#0072B2'),('control','#D55E00')]:
            vs=[v for v in ps if v['stratum']==stratum]
            axes[0,col].scatter([v['tabular_amplitude'] for v in vs],[v['policy_amplitude'] for v in vs],s=13,color=color,label=stratum)
            axes[1,col].scatter([v['policy_amplitude'] for v in vs],[v['average_amplitude'] for v in vs],s=13,color=color)
        axes[0,col].set(title=key,xlabel='Tabular policy amplitude',ylabel='Shared policy amplitude')
        axes[1,col].set(xlabel='Shared policy amplitude',ylabel='Average m amplitude')
        for ax in axes[:,col]:
            ax.set_xscale('log');ax.set_yscale('log')
            ax.axhline(1e-4,color='#555555',linestyle='--',linewidth=.8)
            ax.grid(alpha=.15)
        axes[0,col].set(xlim=(1e-16,2),ylim=(1e-16,1e-2),xticks=[1e-15,1e-10,1e-5,1])
        axes[1,col].set(xlim=(1e-16,1e-2),ylim=(1e-10,1e-3),xticks=[1e-15,1e-10,1e-5])
    axes[0,0].legend();fig.suptitle('Matched tail amplitudes; dashed line is the convergence amplitude threshold (drift also required)');fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/('n24-shared-dynamics.'+ext),dpi=180)
    best=max(range(4),key=lambda i:rows[i]['neural_tabular_label_agreement']);score=rows[best]['neural_tabular_label_agreement']
    lines=['# n24 shared-policy results','','Measured on the frozen selected panel, one seed per configuration. All four configurations and the known-target control are complete. These are finite-horizon observations. The encoder is frozen; the shared scoring head takes SGD steps on squared error to exact IPO or population-DPO target logits, as preregistered. Each update starts from a seeded perturbation of its own residual-qualified fixed point.','','| Configuration | All-prompt agreement | Cyclic | Controls | Unresolved | Policy oscillating | Average m converged | Weak-coupling prompts |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append('| '+row['configuration']+' | '+' | '.join(f'{row[k]:.4f}' for k in ['neural_tabular_label_agreement','cyclic_label_agreement','control_label_agreement','unresolved_share','neural_policy_oscillation_share','average_convergence_share'])+f" | {row['weak_coupling_prompts']} |")
    lines.extend(['',f'Measured p24a score (maximum of four equal-prompt proportions): {score:.6f}, from {keys[best]}; threshold 0.7. Unresolved prompts remain in the denominator. A successful averaging configuration does not alone establish transfer of on-policy oscillation.','','Derived local stability uses the implemented shared-update Jacobian. Reported averaging fast/slow spectra are local diagnostics. The conditional weak-coupling transfer hypothesis is untested when its denominator is zero.','','The registered prior probability of meeting p24a was 0.5. The table resolves that event for this measured panel and seed; it does not estimate transfer to new prompts, encoders or seeds. Selection of unstable tabular cases prevents prevalence claims. All older prerequisite failures and the authorized panel revision remain documented in STATUS.md.'])
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    result={'metrics':{'neural_tabular_label_agreement':score,'label_agreement':score,'configurations':4,'panel_size':len(panel),'control_target_l1':control['metrics']['control_target_l1']},'state':{k:results[best]['state'][k] for k in ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa']},'cost':0.,'tracking_url':None,'configurations':rows,'source_hash':source,'scoring_unit':'maximum over four equal-prompt agreement proportions; state refers to that configuration'}
    (out/'result.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
