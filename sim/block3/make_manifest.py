"""I/O-only manifest construction; no experiment runs on the coordinator."""
import argparse
import json
from pathlib import Path
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument('--output',required=True)
ap.add_argument('--reuse-store',required=True)
args = ap.parse_args()
commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
base = 'bash sim/block3/run.sh sim/block3/experiment.py'
arms = []
for kind in ['BT','probit']:
    for strength in [.5,2]:
        for tau in [.05,.1,.3]:
            arm = dict(name=f'f5-{kind.lower()}-s{strength}-t{tau}'+('-control' if kind=='BT' else ''),
                       command=f'{base} --kind {kind} --strength {strength} --tau {tau} --draw-count 1 --workers 16 --chips 2',
                       chips=2,device='cpu',seed=0,
                       setup=f'F5 {kind}, n=10, utility scale {strength}, tau={tau}; all 5 lambda and 25 alpha values, both starts. Frozen-grid control of T4(a).' if kind=='BT' else f'F5 transitive non-BT probit, n=10, utility scale {strength}, tau={tau}; all lambda/alpha and both starts. Test prereg prediction 3.')
            if kind=='BT':
                arm['expected'] = {'metric':'bt_window_cells','value':0,'tolerance':0}
            arms.append(arm)
for kappa in [0,.25,.5,.75,1]:
    for strength in [.5,1,2]:
        for tau in [.05,.1,.3]:
            for draw in [0,5,10,15]:
                cmd = f'{base} --kind F4 --kappa {kappa} --strength {strength} --tau {tau} --draw-start {draw} --draw-count 5 --workers 16 --chips 2'
                if (kappa,strength,tau,draw)==(.5,1,.1,0):
                    cmd += f' --reuse-store {args.reuse_store}'
                arms.append(dict(name=f'f4-k{kappa}-s{strength}-t{tau}-d{draw}',command=cmd,chips=2,device='cpu',seed=0,
                                 setup=f'F4 n=10, Hodge kappa={kappa}, matched logit RMS={strength}, tau={tau}, draws {draw} through {draw+4}; all 5 sampling mixtures x 25 reward speeds x 2 starts. Analytic centered spectra, fixed points, 30-e-fold stiff trajectories and slow-label bounds.'))
assert len(arms)==192
assert len({a['name'] for a in arms})==192
assert all(Path(a['command'].split()[1]).is_file() and Path(a['command'].split()[2]).is_file() for a in arms)
assert all(a['device']=='cpu' for a in arms)
Path(args.output).write_text(json.dumps({'commit':commit,'arms':arms},indent=2)+'\n')
print(f'Wrote {len(arms)} arms at commit {commit}')
