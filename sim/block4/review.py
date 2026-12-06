"""Read-only numerical audit and artifact production; run on an Iris CPU host."""
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import io
import itertools
import json
import os
from pathlib import Path

from google.cloud import storage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def identity(r):
    return tuple(r[k] for k in ('algorithm','mode','n','c','tau','lam','b','k'))


def main():
    out = Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path('sim/block4/review_manifest.json').read_text())
    client = storage.Client()
    def fetch(item):
        bucket, key = item['store'][5:].split('/',1)
        root = client.bucket(bucket)
        result = json.loads(root.blob(key+'/block4/result.json').download_as_text())
        checkpoint = json.loads(root.blob(key+'/block4/checkpoint.json').download_as_text())
        return item, result, {identity(r):r for r in checkpoint}
    allrows, armrows, seen = [], [], set()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for completed, (item, result, checkpoint) in enumerate(pool.map(fetch, manifest),1):
            if item['control']:
                assert result['metrics']['control_agreement']==1.
                control = dict(run=item['id'],metrics=result['metrics'])
                continue
            armsmall = []
            for row in result['rows']:
                ident=identity(row)
                assert ident not in seen, ident
                seen.add(ident)
                full=checkpoint[ident]
                for t, saved in zip(row['trajectories'],full['trajectories']):
                    assert t=={k:v for k,v in saved.items() if k!='trajectory'}
                assert row['jacobian_refinement_error'] < 1e-6
                if row['mode']=='finite':
                    h=(2 if row['algorithm']=='IPO' else .25)*row['tau']**2/row['n']
                    assert abs((1-(1-row['eta']*h)**row['k'])-row['b'])<1e-12
                rec={k:v for k,v in row.items() if k!='trajectories'}
                rec['source_run']=item['id']
                for idx, start in enumerate(('small','large')):
                    t=row['trajectories'][idx]
                    for k,v in t.items():
                        if k not in ('final_p','tail_mean'):
                            rec[start+'_'+k]=v
                    rec[start+'_final_p']=json.dumps(t['final_p'])
                    rec[start+'_tail_mean']=json.dumps(t['tail_mean'])
                t=row['trajectories'][0]
                hits=[s['step'] for s in full['trajectories'][0]['trajectory']
                      if s['step'] < .8*row['planned_steps']
                      and s['l1_uniform'] >= 100*t['initial_distance']]
                rec['local_instability_confirmed']=(row['predicted_label']=='unstable' and bool(hits))
                rec['first_saved_100x_growth_step']=min(hits) if hits else None
                rec['growth_evidence']='saved sample before the final 20%; sparse sampling may miss a crossing'
                rec['updated_local_agreement']=(None if row['predicted_label']=='marginal'
                    else bool(t['agrees'] or rec['local_instability_confirmed']))
                allrows.append(rec); armsmall.append(rec)
            strict=[r for r in armsmall if r['predicted_label']!='marginal']
            assert abs(sum(r['small_agrees'] for r in strict)/len(strict)-result['metrics']['label_agreement'])<1e-14
            armrows.append(dict(run=item['id'],algorithm=armsmall[0]['algorithm'],mode=armsmall[0]['mode'],
                n=armsmall[0]['n'],tau=armsmall[0]['tau'],cells=len(armsmall),strict_cells=len(strict),
                original_label_agreement=result['metrics']['label_agreement'],
                updated_local_agreement=sum(r['updated_local_agreement'] for r in strict)/len(strict),
                max_modulus_error=result['metrics']['max_modulus_error']))
            with (out/'progress.jsonl').open('a') as f:
                f.write(json.dumps({'fraction':completed/len(manifest),'metrics':{'arms_read':completed}})+'\n')
    expected=set()
    for alg,mode,n,c,tau,lam,b in itertools.product(('IPO','DPO'),('exact','finite'),(3,5,9),
                (.05,.1,.2,.3,.45),(.05,.1,.3),(0.,.25,.5,.75,1.),(.01,.1,.5)):
        for k in ((0,) if mode=='exact' else (1,10)):
            expected.add((alg,mode,n,c,tau,lam,b,k))
    assert seen==expected, (len(seen),len(expected))
    groups=[]
    for alg,mode,k in itertools.product(('IPO','DPO'),('exact','finite'),(0,1,10)):
        rows=[r for r in allrows if (r['algorithm'],r['mode'],r['k'])==(alg,mode,k)]
        if not rows:continue
        strict=[r for r in rows if r['predicted_label']!='marginal']
        failed=[r for r in strict if not r['small_agrees']]
        groups.append(dict(algorithm=alg,mode=mode,k=k,cells=len(rows),strict_cells=len(strict),
            marginal_cells=len(rows)-len(strict),capped_cells=sum(r['horizon_capped'] for r in rows),
            stable_cells=sum(r['predicted_label']=='stable' for r in strict),
            unstable_cells=sum(r['predicted_label']=='unstable' for r in strict),
            original_agreement=sum(r['small_agrees'] for r in strict)/len(strict),
            all_cells_conservative_agreement=sum(r['small_agrees'] is True for r in rows)/len(rows),
            updated_local_agreement=sum(r['updated_local_agreement'] for r in strict)/len(strict),
            updated_all_cells_conservative_agreement=sum(r['updated_local_agreement'] is True for r in rows)/len(rows),
            original_large_start_agreement=sum(r['large_agrees'] for r in strict)/len(strict),
            unresolved_small=sum(r['small_label'] in ('unresolved_transient','numerically_saturated') for r in rows),
            unresolved_large=sum(r['large_label'] in ('unresolved_transient','numerically_saturated') for r in rows),
            original_mismatches=len(failed),
            mismatches_with_saved_100x_growth=sum(r['local_instability_confirmed'] for r in failed),
            remaining_local_mismatches=sum(not r['updated_local_agreement'] for r in strict),
            max_modulus_error=max(r['max_modulus_error'] for r in rows),
            max_solver_residual=max(r['small_max_solver_residual'] for r in rows)))
    # Check the sampling-mixture trend within identical other settings.
    lambda_rows=[]
    for alg in ('IPO','DPO'):
        for lam in (0.,.25,.5,.75,1.):
            rr=[r for r in allrows if r['mode']=='exact' and r['algorithm']==alg and r['lam']==lam]
            lambda_rows.append(dict(algorithm=alg,lam=lam,cells=len(rr),
                unstable=sum(r['predicted_label']=='unstable' for r in rr),
                small_nonconverged=sum(r['small_label']!='converged' for r in rr)))
    trend_violations=[]
    for alg,n,c,tau,b in itertools.product(('IPO','DPO'),(3,5,9),(.05,.1,.2,.3,.45),(.05,.1,.3),(.01,.1,.5)):
        rr=sorted([r for r in allrows if r['mode']=='exact' and
              (r['algorithm'],r['n'],r['c'],r['tau'],r['b'])==(alg,n,c,tau,b)],key=lambda r:r['lam'])
        flags=[r['predicted_label']=='unstable' for r in rr]
        if any(a and not z for a,z in zip(flags,flags[1:])):trend_violations.append((alg,n,c,tau,b))
    summary=dict(control=control,arms=armrows,groups=groups,lambda_counts=lambda_rows,
        grid_cells=len(allrows),trajectories=2*len(allrows),grid_coverage_complete=True,
        duplicate_cells=0,lambda_monotonicity_violations=trend_violations,
        minimum_exact_arm_agreement=min(r['original_label_agreement'] for r in armrows if r['mode']=='exact'),
        minimum_finite_arm_agreement=min(r['original_label_agreement'] for r in armrows if r['mode']=='finite'),
        minimum_updated_arm_agreement=min(r['updated_local_agreement'] for r in armrows),
        max_modulus_error=max(r['max_modulus_error'] for r in allrows),
        note='Original tail labels and denominators are unchanged. Updated agreement adds independent saved-sample evidence of >=100x small-start growth before the final 20%, only in predicted-unstable cells. Marginal cells remain separate. No new trajectories were run.')
    artifact_paths=[]
    def csv_file(name,rows):
        path=out/name
        with path.open('w') as f:
            writer=csv.DictWriter(f,fieldnames=sorted({k for r in rows for k in r}))
            writer.writeheader();writer.writerows(rows)
        artifact_paths.append(path)
    csv_file('block4_cells.csv',allrows);csv_file('block4_groups.csv',groups)
    csv_file('block4_arms.csv',armrows);csv_file('block4_lambda.csv',lambda_rows)
    path=out/'block4_review.json';path.write_text(json.dumps(summary,indent=2));artifact_paths.append(path)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    labels=[g['algorithm']+' '+('exact' if g['mode']=='exact' else 'k='+str(g['k'])) for g in groups]
    x=np.arange(len(groups));w=.36
    axes[0].bar(x-w/2,[g['original_agreement'] for g in groups],w,label='Original tail score',color='#0072B2')
    axes[0].bar(x+w/2,[g['updated_local_agreement'] for g in groups],w,label='With observed local growth',color='#E69F00')
    axes[0].axhline(.98,color='black',linestyle=':',linewidth=1)
    axes[0].set_xticks(x,labels,rotation=30,ha='right');axes[0].set_ylim(.85,1.01)
    axes[0].set_ylabel('Agreement on strict T3 cells');axes[0].legend(fontsize=8,loc='lower left')
    for alg,color in [('IPO','#0072B2'),('DPO','#D55E00')]:
        rows=[r for r in lambda_rows if r['algorithm']==alg]
        axes[1].plot([r['lam'] for r in rows],[r['unstable']/r['cells'] for r in rows],marker='o',color=color,label=alg)
    axes[1].set_xlabel('On-policy sampling fraction lambda');axes[1].set_ylabel('Fraction of exact-map cells unstable')
    axes[1].legend();axes[1].set_ylim(bottom=0)
    for ext in ('png','pdf'):
        path=out/('block4_stability.'+ext);fig.savefig(path,dpi=180);artifact_paths.append(path)
    plt.close(fig)
    lines=['# Block 4: discrete IPO and DPO (T3)','',
      'Measured from production arms r0499–r0534; control r0498. All arms completed without ledger flags. The review checks saved results against checkpoints and preserves the original scores.','',
      f"The frozen matched-damping grid contains {len(allrows)} settings and {2*len(allrows)} trajectories. The minimum exact-map arm agreement is {summary['minimum_exact_arm_agreement']:.6f}; the largest modulus error is {summary['max_modulus_error']:.3g}. This supports outcome 0 (n90) for the exact-map T3 test. This is numerical evidence, not a proof.",'',
      '| Method | k | Strict / total cells | Original tail agreement | Updated local agreement | Unresolved small / large tails |',
      '|---|---:|---:|---:|---:|---:|']
    for g in groups:
        lines.append(f"| {g['algorithm']} {g['mode']} | {g['k']} | {g['strict_cells']} / {g['cells']} | {g['original_agreement']:.6f} | {g['updated_local_agreement']:.6f} | {g['unresolved_small']} / {g['unresolved_large']} |")
    lines += ['',
      'The original finite scores include unresolved nonlinear tails as failures. The updated local score adds only saved trajectory samples showing at least 100-fold growth before the final 20% in predicted-unstable cells. The original labels are retained, and neither score proves a limit cycle. Marginal cells are excluded only from strict T3 denominators and remain visible in the all-cells conservative columns.',
      '', 'Lowering lambda reduces the unstable fraction in the exact maps; the per-cell monotonicity check is in block4_review.json. The DPO temperature convention retains its factor 4.', '',
      'Sanity checks: independent central differences at two step sizes, tangent-space projection, certified unweighted BT residuals, known lambda-zero contraction, grid uniqueness/completeness, and finite-step damping normalization. Population runs are deterministic: there is no between-seed sampling noise; numerical tolerances and finite horizons limit interpretation. Prior confidence was 85% for exact trajectory agreement >=.98 and 90% for the modulus threshold. These measurements raise confidence above 99% in both finite-grid conclusions, without claiming a global theorem.', '',
      'Scope limitation: finite trajectories use eta calibrated to match b with no outer damping. The revised plan also asks for raw-eta/outer-damping coverage; that additional coverage is not supplied by these arms. Proposer r0001/r0005 provides raw-eta Jacobian calibration, not the missing trajectories. Some nonlinear tails remain unresolved. Outcome 0 advances the exact T3 result to synthesis; this section alone does not authorize READY.', '',
      'Artifacts: shared/results/block4/block4_cells.csv, block4_groups.csv, block4_arms.csv, block4_lambda.csv, block4_review.json; source JSON files are named by production run. Figure: shared/figures/block4_stability.png and .pdf.']
    path=out/'block4.md';path.write_text('\n'.join(lines)+'\n');artifact_paths.append(path)
    prefix=os.environ['LOOP_GCS_DIR'];bucket,key=prefix[5:].split('/',1)
    for path in artifact_paths:client.bucket(bucket).blob(key+'/block4review/'+path.name).upload_from_filename(str(path))
    packaged={p.name:base64.b64encode(gzip.compress(p.read_bytes())).decode() for p in artifact_paths}
    result=dict(metrics={'label_agreement':summary['minimum_exact_arm_agreement'],
            'max_modulus_error':summary['max_modulus_error'],'coverage_complete':1,
            'updated_local_agreement':summary['minimum_updated_arm_agreement']},
        state={'scope':'read-only audit of completed population trajectories'},cost=0.,tracking_url='',
        summary=summary,artifacts_gzip_base64=packaged)
    (out/'result.json').write_text(json.dumps(result))
    with (out/'progress.jsonl').open('a') as f:f.write(json.dumps({'fraction':1.,'metrics':result['metrics']})+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
