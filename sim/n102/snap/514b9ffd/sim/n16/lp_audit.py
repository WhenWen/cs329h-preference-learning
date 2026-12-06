"""Compare lottery statistics on retained successful neighbors; no inference."""
import json, os
from pathlib import Path
from sim.n16.analysis import matrix_stats

def main():
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True,parents=True)
    paths=sorted(Path('sim/n16/lp_audit_artifacts').glob('*/matrices.jsonl'));assert paths
    (out/'progress.jsonl').write_text(json.dumps({'fraction':0,'metrics':{}})+'\n')
    rows=[]
    for path in paths:
        for line in path.read_text().splitlines():
            r=json.loads(line)
            for order,P in r['matrices'].items():
                old=r['stats'][order];new=matrix_stats(P,r['logit_matrices'].get(order))
                rows.append({'source_run':path.parent.name,'item':r['id'],'order':order,
                    'support_changed':old['maximal_support_union']!=new['maximal_support_union'],
                    'borda_outside_changed':old['borda_outside_support']!=new['borda_outside_support'],
                    'max_lottery_difference':max(abs(a-b) for a,b in zip(old['maximal_lottery'],new['maximal_lottery'])),
                    'l1_set_difference':abs(old['l1_borda_equilibrium_set']-new['l1_borda_equilibrium_set']),
                    'l1_selected_difference':abs(old['l1_borda_maximal_lottery']-new['l1_borda_maximal_lottery']),
                    'old':old,'new':new})
    (out/'audit.json').write_text(json.dumps(rows,indent=2))
    metrics={'matrices':len(rows),'support_changes':sum(r['support_changed'] for r in rows),
             'borda_outside_changes':sum(r['borda_outside_changed'] for r in rows),
             'max_l1_set_difference':max(r['l1_set_difference'] for r in rows),
             'max_lottery_difference':max(r['max_lottery_difference'] for r in rows),
             'share_no_condorcet':None,'share_no_condorcet_single_order':None}
    (out/'result.json').write_text(json.dumps({'metrics':metrics,'state':{'scope':'successful neighboring Qwen7B cells; no new inference'},'cost':0,'tracking_url':None}))
    with (out/'progress.jsonl').open('a') as f:f.write(json.dumps({'fraction':1,'metrics':metrics})+'\n')
    print(json.dumps(metrics))
if __name__=='__main__':main()
