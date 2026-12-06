"""I/O-only launch manifest. Existing parent cells are excluded, not repeated."""
import json
from pathlib import Path
import subprocess

out=Path('/scr/kaiyue/research-loop-test/rc-probe/settings-runs/cs329h-cycles/jobs/j0203/output.json')
commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
arms=[]
for family,count in [('F2',7),('F3',6),('F4',300),('Arena',1)]:
    for index in range(count):
        for tau in (.05,.1,.3):
            for signal in ('ipo','dpo'):
                reused=family in ('F2','F3') and tau in (.05,.1)
                methods='nashmd_decay' if reused else 'nashmd,nashmd_decay,omwu,avg_const,avg_harm,avg_pow'
                chips=1 if reused else 2
                workers=1 if reused else 16
                arm=dict(name=f'n15b-{family}-{index}-t{tau:g}-{signal}'+('-decay' if reused else ''),
                         command=f'bash sim/n15b/run.sh --family {family} --index {index} --tau {tau} --signal {signal} --methods {methods} --cap 100000 --workers {workers} --budget-s 300',
                         chips=chips,device='cpu',seed=0,
                         setup=f'{family} matrix {index}, tau={tau}, {signal.upper()} signal. '+
                         ('New decreasing Nash-MD setting only; parent fixed-step/averaging cells reused from r0697,r0698,r0701,r0702. ' if reused else
                          'Nash-MD (fixed and decreasing steps), optimistic updates, constant/harmonic/power-law past-policy averaging; full parent step grid. ')+
                         'Both start sizes; first and sustained true E_tau<1e-6, endpoint policy, actual query count, wall time, spectra and censored label bounds. No repeated seeds.')
                arms.append(arm)
assert len(arms)==1884
assert len({a['name'] for a in arms})==len(arms)
assert Path('sim/n15b/run.sh').is_file() and Path('sim/n15b/run.py').is_file()
assert all(a['device']=='cpu' for a in arms)
out.write_text(json.dumps(dict(commit=commit,arms=arms),indent=1)+'\n')
print(f'Wrote {len(arms)} arms at {commit}; 1832 full shards, 52 new-schedule shards; 52 parent matrix/tau/signal cells reused.')
