"""Run the qualified n16i HF path, then compare primary logit-averaged flags."""
import json, os, sys, time
from pathlib import Path
import numpy as np
from sim.n22.robustness import find_group, read_group, flags, PREDICTIONS, progress

def main():
    t0=time.time()
    from sim.n16i.cell import main as run
    run()
    out=Path(os.environ['LOOP_RUN_DIR']);res=json.loads((out/'result.json').read_text());state=res['state']
    records=[json.loads(l) for l in (out/'matrices.jsonl').read_text().splitlines()]
    if len(records)!=state['count'] or res['metrics']['make_record_failures']:
        raise RuntimeError('Precision arm has missing matrices')
    baseline,provenance=read_group(find_group(state['judge'],'off'),[r['id'] for r in records])
    if len(baseline)!=len(records):raise RuntimeError('Missing matched bf16 baseline')
    rows=[]
    for r in records:
        P=np.asarray(r['matrices']['logit_average']);Q=np.asarray(baseline[r['id']]['matrices']['logit_average'])
        a,b=flags(P),flags(Q)
        rows.append(dict(id=r['id'],baseline_run=baseline[r['id']]['source_run'],fp32=a,bf16=b,
                         flag_flip=int(a['no_condorcet']!=b['no_condorcet']),winner_flip=int(a['winner']!=b['winner']),
                         max_abs_dP=float(np.max(abs(P-Q))),edge_sign_flips=int(np.sum(((P>.5)!=(Q>.5))[np.triu_indices(len(P),1)]))))
    (out/'precision-comparison.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (out/'baseline-provenance.json').write_text(json.dumps(provenance,indent=2))
    res['metrics'].update(PREDICTIONS)
    res['metrics'].update(primary_prevalence_gap=float(np.mean([r['fp32']['no_condorcet']-r['bf16']['no_condorcet'] for r in rows])),
                          primary_flag_flips=sum(r['flag_flip'] for r in rows),primary_winner_flips=sum(r['winner_flip'] for r in rows))
    res['cost']=len(state['gpus'])*(time.time()-t0)/3600
    (out/'result.json').write_text(json.dumps(res,indent=2,allow_nan=False));progress(out,1,res['metrics'])

if __name__=='__main__':main()
