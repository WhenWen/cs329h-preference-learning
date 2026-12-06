"""Audit the early all-arm snapshot on a compute host, without new dynamics."""
import json
from pathlib import Path
from collections import Counter
from sim.n01.experiment import Store
from sim.n01e.experiment import load_parents,region,score,STATE_KEYS

def main():
    source=Path('sim/n01e/early_snapshot_j0234.json')
    entries=json.loads(source.read_text()); parents=load_parents()
    assert len(entries)==254
    by_id={int(e['ledger']['arm'].rsplit('-',1)[1]):e for e in entries}
    assert set(by_id)==set(range(254))
    horizon={}; incomplete=[]; flags=[]; states=[]
    for factor in (10,100):
        complete=recovered=0; classes=Counter()
        for i,e in by_id.items():
            data=e['result']
            m=(data or {}).get('metrics',{})
            if not m:
                for p in reversed(e['progress']):
                    if f'completed_large_{factor}H' in p['metrics']:
                        m=p['metrics'];break
            complete+=int(m.get(f'completed_large_{factor}H',0))
            recovered+=int(m.get(f'recovered_large_{factor}H',0))
            for cls in ('below_window_slow_return','face_starvation','upper_edge_hysteresis_candidate','other'):
                classes[cls]+=int(m.get(f'class_{cls}_{factor}H',0))
        horizon[str(factor)]=dict(completed=complete,recovered=recovered,nonconverged=complete-recovered,
                                 unmeasured=254-complete,agreement_lower=score(recovered),
                                 agreement_upper=score(recovered+254-complete),class_counts=dict(classes))
    for i,e in by_id.items():
        ledger=e['ledger']; result=e['result'] or {}
        if result.get('state'):states.append(result['state'])
        if ledger.get('flags'):flags.append(dict(id=ledger['id'],flags=ledger['flags']))
        reached=[p['metrics'] for p in e['progress'] if 'reached_t' in p['metrics']]
        for before,after in zip(reached,reached[1:]):
            assert after['reached_t']>=before['reached_t'], (i,'nonmonotone checkpoint times')
        if not result.get('metrics',{}).get('completed_cells'):
            incomplete.append(dict(id=ledger['id'],arm=ledger['arm'],cell_id=i,status=ledger['status'],
                exit_code=e['exit_code'],error=result.get('error'),region=region(parents[i]),
                n=parents[i]['n'],tau=parents[i]['tau'],alpha=parents[i]['alpha'],lam=parents[i]['lam'],
                progress_lines=len(e['progress']),first_checkpoint=reached[0] if reached else None,
                latest_checkpoint=reached[-1] if reached else None,
                preemptions=ledger.get('preemptions'),waiting_now=ledger.get('waiting_now')))
    report=dict(source='all 254 n01e ledger rows, every progress line, available result and exit files',
                statuses=dict(Counter(e['ledger']['status'] for e in entries)),
                exit_codes=dict(Counter(str(e['exit_code']).strip() for e in entries)),
                below_window_share=193/254,regions=dict(Counter(region(r) for r in parents)),
                horizon=horizon,incomplete=incomplete,flags=flags,
                stop=[],decision='Retain all unique required cells: time-budget exits and finite nonconvergence do not establish scientific divergence or domination.')
    store=Store();out=store.root/'shared/results/block1/n01e';out.mkdir(parents=True,exist_ok=True)
    (out/f'early_read_{store.run}.json').write_text(json.dumps(report,indent=2))
    (out/f'early_snapshot_{store.run}.json').write_bytes(source.read_bytes())
    for p in out.iterdir():store.put(p)
    metrics=dict(below_window_share=193/254,label_agreement_large_10H=horizon['10']['agreement_lower'],
                 label_agreement_large_100H=horizon['100']['agreement_lower'],
                 label_agreement_large_10H_upper=horizon['10']['agreement_upper'],
                 label_agreement_large_100H_upper=horizon['100']['agreement_upper'],
                 label_agreement=horizon['100']['agreement_lower'],arms_audited=254,
                 completed_10H=horizon['10']['completed'],completed_100H=horizon['100']['completed'])
    state={k:max(s[k] for s in states) for k in STATE_KEYS}
    store.progress(1.,metrics);store.result(metrics,state)
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
