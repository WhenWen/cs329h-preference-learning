"""I/O only: capture explicit delivery authority and named missing arms."""
import argparse
import json
from pathlib import Path
import shutil
HERE=Path(__file__).resolve().parent
NAMED=('r0346','r0576','r7569','r7608','r7850','r13455','r13538')


def main():
    p=argparse.ArgumentParser();p.add_argument('--records',type=Path,required=True);a=p.parse_args()
    plan=json.loads((a.records/'plan.json').read_text());node=next(n for n in plan['nodes'] if n['id']=='n100')
    assert plan['rev']>=102 and 'no longer waits' in node['setup'], 'explicit revised delivery authority required'
    rows={r['id']:r for r in (json.loads(l) for l in (a.records/'ledger.jsonl').read_text().splitlines())}
    questions=[json.loads(l) for l in (a.records/'questions.jsonl').read_text().splitlines()]
    out=HERE/'inputs/delivery100';out.mkdir(parents=True,exist_ok=True)
    data={'revision':plan['rev'],'setup':node['setup'],'authorized_nodes':['n03','n11','n17','n16i'],
          'named_arms':{run:{k:rows[run].get(k) for k in ['id','node','arm','status','progress','metrics','flags','finished_at']} for run in NAMED},
          'q0090':next(q for q in questions if q['id']=='q0090')}
    (out/'authorization.json').write_text(json.dumps(data,indent=2))
    shutil.copyfile(a.records/'runs/r21182/result.json',out/'r21182-result.json')

if __name__=='__main__':main()
