"""I/O only: stage independently audited source readers and real-data notes."""
from pathlib import Path
import json,shutil

def refresh(records,shared,dest):
    dest.mkdir(parents=True,exist_ok=True)
    copies={
      'r6087-review.json':'n16/r6087/review_report.json',
      'r7166-summary.json':'n16b/r7166/summary.json',
      'r7166-corrections.json':'n16b/r7166/prediction-corrections.json',
      'r0773-pooled.json':'block5/r0773_pooled_review.json',
      'r1032-graph-results.csv':'10/r1032/graph_results.csv',
      'n13b-original-starts.csv':'n13b/review-j0308/original-starts.csv',
      'n13b-reuse.json':'n13b/review-j0308/reuse.json',
      'n13b-review-counts.json':'n13b/review-j0308/review-counts.json',
      'r7178-cells.csv':'n15b/final-j0302/read-r7178/cells.csv',
      'r7178-summary.json':'n15b/final-j0302/read-r7178/final-summary.json',
      'j0279-tie-null.md':'proposer/j0279-tie-null.md',
      'j0243-crossfit.md':'proposer/j0243-rapidata-crossfit.md',
      'r7161-per-prompt.csv':'proposer/r7161-rapidata-per-prompt.csv',
      'r7161-pooling.csv':'proposer/r7161-rapidata-criteria-pooling.csv',
      'r6087-amendment.md':'n16/prereg-amendments-j0247.md',
    }
    for name,rel in copies.items():
        f=shared/'results'/rel
        if f.exists():shutil.copyfile(f,dest/name)
    registry={}
    def add(pid,run,key,unit,method='reuse independent raw-unit reader; no shard aggregation',file=None,keys=None):
        file=file or run+'-result.json'
        registry[pid]=dict(file=file,keys=keys or ['metrics',key],unit=unit,runs=[run],method=method)
        f=records/'runs'/run/'result.json'
        if f.exists() and not (dest/file).exists():shutil.copyfile(f,dest/file)
    add('p01a','r3279','jacobian_agreement','5625 F1 cells; independent full-grid reader')
    add('p01b','r3279','boundary_match_share','45 F1 n/c/tau groups; alpha-boundary comparison')
    for p,key,unit in [('p05a','borda_rank_agreement','317 distinct matrices'),('p05b','c3_slope','156 identifiable curves; median'),('p05c','bias_slope_near_onpolicy','1401 identifiable curves; median')]:
        add(p,'r0773',key,unit,file='r0773-pooled.json')
    add('p05d1','r0908','crossover_ratio_median','233 identified curves; median')
    add('p05d2','r0908','t2d_upper_violations','9900 saved curve cells')
    add('p05e2','r1039','frozen_ratio_median','188 identifiable paired curves; median')
    add('p01e1','r6924','below_window_share','254 original large-start misses')
    add('p01e2','r6924','label_agreement_large_10H','5625 original cells, unresolved as miss')
    add('p07b1','r3287','noise_law_slope','matched noise-law grid; independent reader')
    # R6 static prevalence is the identical full-sample statistic in every dynamics shard.
    add('p18b1','r6909','primary_max_gain','28 primary dataset/cluster/matching cells; maximum')
    add('p17a','r2210','share_no_condorcet','61509 sampled prompts; equal aspect weights')
    # Other matrix/prompt scopes need their full raw joins; do not select a favorable arm.
    (dest/'registry.json').write_text(json.dumps(registry,indent=1))
    for run in ['r7070','r7161','r0994','r3279','r0640','r3333','r6909']:
        f=records/'runs'/run/'result.json'
        if f.exists():shutil.copyfile(f,dest/(run+'-result.json'))
    log=records/'runs/r7070/stdout.log'
    if log.exists(): shutil.copyfile(log,dest/'r7070-stdout.log')
    # Small immutable run audit: these are the assembly runs under review.
    for run in ['r7158','r6926','r6929','r7071','r7073','r7163','r7164','r7165','r7167']:
        for name in ['result.json','progress.jsonl','stdout.log','exit_code']:
            f=records/'runs'/run/name
            if f.exists():
                out=dest/'assembly-runs'/run/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,out)
