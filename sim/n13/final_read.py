"""Aggregate all existing N13 artifacts; CPU-host-only, no trajectory reruns."""
import csv
import json
import os
import tarfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
import numpy as np
import matplotlib.pyplot as plt
from google.cloud import storage
import early_read


def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def main():
    root=Path(os.environ['LOOP_RUN_DIR']); deliver=root/'deliver'
    out=deliver/'results'/'hopf'/'final-j0084';out.mkdir(parents=True)
    figs=deliver/'figures';figs.mkdir()
    early_read.raw=out/'raw';early_read.raw.mkdir()
    manifest=json.loads(Path('sim/n13/final_snapshot.json').read_text())
    arms=[r for r in manifest if r['node']=='n13' and 'first_lyapunov_coefficient' in r.get('metrics',{})]
    assert len(arms)==72 and all(r['status']=='done' and not r.get('flags') for r in arms)
    summaries=[]
    with ThreadPoolExecutor(max_workers=12) as pool:
        for s in pool.map(early_read.read_arm,arms):
            summaries.append(s)
            with (root/'progress.jsonl').open('a') as f:
                f.write(json.dumps(dict(fraction=len(summaries)/72,metrics=dict(arms_read=len(summaries))))+'\n')
    rows=[]
    for path in sorted(early_read.raw.glob('*-trajectories.csv')):
        rid=path.name.split('-')[-2]
        for row in csv.DictReader(path.open()): row['run_id']=rid;rows.append(row)
    key=lambda r:(int(r['n']),float(r['c']),r['edge_name'])
    groups=defaultdict(list)
    for r in rows: groups[key(r)].append(r)
    assert len(rows)==29376 and len({(*key(r),r['alpha_id'],r['start_id']) for r in rows})==len(rows)
    coeff=[];scores=[];scaling=[];candidates=[];candidate_cells=[]
    for s in summaries:
        for r in s['candidate_starts']:candidates.append(r)
        for r in s['candidate_cells']:
            r['run_id']=s['run_id'];candidate_cells.append(r)
    for k,rs in sorted(groups.items()):
        n,c,edge=k
        sources=[s for s in summaries if (s['coefficient']['n'],s['coefficient']['c'],s['coefficient']['edge'])==k]
        h=sources[0]['coefficient']
        coeff.append(dict(n=n,c=c,edge=edge,alpha=h['alpha'],l1=h['l1'],frequency=h['frequency'],
                          crossing_slope_log_alpha=h['crossing_slope_log_alpha'],pair_isolated=h['pair_isolated'],
                          eigen_residual=h['eigen_residual'],run_ids=' '.join(s['run_id'] for s in sources)))
        small=[r for r in rs if r['start_id']=='radial-00']
        # Explicitly retain the original classifier and denominator for both
        # partitions; no boundary approach is relabeled as permanent here.
        large=[r for r in rs if r['start_id']!='radial-00']
        unresolved=[r for r in rs if r['resolved']!='True']
        matched=lambda subset:sum(r['label_matches']=='True' for r in subset)/len(subset)
        score=dict(n=n,c=c,edge=edge,trajectories=len(rs),label_agreement_original=matched(rs),
                   label_agreement_small_original=matched(small),small_denominator=len(small),
                   label_agreement_large_original=matched(large),large_denominator=len(large),
                   label_agreement_reclassified=None,unresolved_trajectories=len(unresolved),
                   raw_bistable_cells=sum(len(s['candidate_cells']) for s in sources))
        score.update(Counter(r['label'] for r in rs));scores.append(score)
        # The smallest start isolates the local orbit born at the edge and
        # avoids mixing it with remote branches or starvation transients.
        points=[r for r in small if r['grid_kind']=='near' and float(r['max_real_eigenvalue'])>0
                and r['label']=='limit_cycle_candidate' and r['slow']=='False']
        distances=np.array([abs(float(r['relative_distance'])) for r in points])
        amps=np.array([float(r['oscillation_amplitude']) for r in points])
        slope=float(np.polyfit(np.log(distances),np.log(amps),1)[0]) if len(points)>=3 else None
        scaling.append(dict(n=n,c=c,edge=edge,eligible_points=len(points),loglog_slope=slope,
                            distances=distances.tolist(),amplitudes=amps.tolist(),
                            reason='descriptive finite-range fit on smallest-start recurrent near-edge tails; not proof' if slope is not None else 'insufficient qualified points'))
    write_csv(out/'coefficients.csv',coeff);write_csv(out/'original_scores.csv',scores)
    write_csv(out/'candidate_starts.csv',candidates);write_csv(out/'candidate_cells.csv',candidate_cells)
    (out/'amplitude_scaling.json').write_text(json.dumps(scaling,indent=2))
    labels=Counter(r['label'] for r in rows)
    metrics=dict(production_arms=72,trajectories=len(rows),alpha_cells=816,
        reported_bistable_cells=len(candidate_cells),candidate_starts=len(candidates),
        unresolved_trajectories=sum(r['resolved']!='True' for r in rows),
        label_agreement_original=sum(r['label_matches']=='True' for r in rows)/len(rows),
        lower_l1_negative=all(h['l1']<0 for h in coeff if h['edge']=='lower'),
        upper_l1_positive=all(h['l1']>0 for h in coeff if h['edge']=='upper'),
        solver_failures=labels.get('solver_failure',0))
    summary=dict(metrics=metrics,state=dict(raw_labels=dict(labels),classification_complete=False,
                 reason='original artifacts lack full reward and vertex dwell histories; no escape-time or sampling-floor intervention'),
                 coefficients=coeff,scores=scores,scaling=scaling,cost=0.,tracking_url=None)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    fig,axs=plt.subplots(2,3,figsize=(10,6),sharex=True)
    colors={.2:'#0072B2',.45:'#D55E00'}
    for k,rs in sorted(groups.items()):
        n,c,edge=k;ax=axs[int(edge=='upper'),[3,5,9].index(n)]
        small=[r for r in rs if r['start_id']=='radial-00']
        ax.scatter([float(r['alpha'])/float(r['edge_alpha']) for r in small],
                   [float(r['oscillation_amplitude']) for r in small],s=12,color=colors[c],label=f'c={c:g}')
        ax.axvline(1,color='gray',ls='--',lw=.6);ax.set_xscale('log');ax.set_yscale('symlog',linthresh=1e-5);ax.set_ylim(0,1.2)
        ax.set_title(f'n={n}, {edge} edge');ax.set_xlabel('alpha / edge alpha');ax.set_ylabel('Policy peak-to-peak amplitude')
    for ax in axs.flat:ax.legend(fontsize=8)
    fig.suptitle('N13 smallest-start amplitudes (finite horizons; unresolved tails retained)')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(figs/f'n13-small-start-amplitudes.{ext}',dpi=200)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3.5))
    for edge,marker in [('lower','o'),('upper','s')]:
        hs=[h for h in coeff if h['edge']==edge]
        ax.plot(range(6),[h['l1'] for h in hs],marker=marker,label=edge)
    ax.axhline(0,color='gray',lw=.8);ax.set_xticks(range(6),[f'{n}, {c}' for n in [3,5,9] for c in [.2,.45]])
    ax.set(xlabel='n, c',ylabel='First Lyapunov coefficient');ax.legend();fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(figs/f'n13-hopf-criticality.{ext}',dpi=200)
    plt.close(fig)
    bundle=root/'n13-final-artifacts.tar.gz'
    with tarfile.open(bundle,'w:gz') as tar:
        for p in sorted(deliver.rglob('*')):
            if p.is_file():tar.add(p,arcname=str(p.relative_to(deliver)))
    uri=os.environ['LOOP_GCS_DIR'].rstrip('/');bucketname,_,prefix=uri[5:].partition('/')
    bucket=storage.Client().bucket(bucketname)
    bucket.blob(prefix+'/keep/n13-final-artifacts.tar.gz').upload_from_filename(str(bundle))
    for p in [out/'summary.json',out/'candidate_starts.csv',out/'coefficients.csv',out/'original_scores.csv']:
        bucket.blob(prefix+'/keep/'+p.name).upload_from_filename(str(p))
    summary['artifacts']=uri+'/keep/n13-final-artifacts.tar.gz'
    (root/'result.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(metrics),flush=True)

if __name__=='__main__':main()
