"""n92 local snapshot (file I/O only; no computation beyond copying and filtering).

Usage on the agent machine, before each CPU render arm:
  python3 sim/assembly/pass92.py --records <campaign dir> --shared <shared dir>
then commit sim/assembly/inputs and launch `bash sim/assembly/run92.sh` on the cpu pool.
"""
import argparse, datetime, json, pathlib, shutil, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--records', type=pathlib.Path, required=True)
    p.add_argument('--shared', type=pathlib.Path, required=True)
    p.add_argument('--pass-name', default='pass-n92')
    a = p.parse_args()
    # 1. Refresh ledger.json, inventory, owner sections and the n91 manifest (no SUMMARY edits).
    subprocess.run([sys.executable, str(ROOT / 'snapshot.py'), '--records', str(a.records), '--shared', str(a.shared),
                    '--pass-name', a.pass_name, '--no-summary'], check=True)
    dest = ROOT / 'inputs' / 'n92'
    dest.mkdir(parents=True, exist_ok=True)
    state = json.loads((a.records / 'state.json').read_text())
    nodes = {k: {'status': v.get('status'), 'finished_at': v.get('finished_at'), 'outcome': v.get('outcome'),
                 'summary': (v.get('summary') or '')[:1500]} for k, v in state['nodes'].items()}
    (dest / 'node_status.json').write_text(json.dumps(nodes, indent=1))
    plan = json.loads((a.records / 'plan.json').read_text())
    preds = [dict(q, node=n['id']) for n in plan['nodes'] for q in n.get('predictions', [])]
    (dest / 'plan_predictions.json').write_text(json.dumps({'rev': plan.get('rev'), 'predictions': preds}, indent=1))
    shutil.copyfile(a.records / 'predictions.jsonl', dest / 'scored_predictions.jsonl')
    shutil.copyfile(a.records / 'theory.md', dest / 'theory.md')
    # 2. Mark finality in the manifest so render.py titles agree with the n92 rule.
    spec = {b['id']: b for b in json.loads((ROOT / 'blocks92.json').read_text())['blocks']}
    man_path = ROOT / 'inputs' / 'manifest.json'
    man = json.loads(man_path.read_text())
    for b in man['blocks']:
        s = spec[b['id']]
        b['final'] = all(nodes.get(n, {}).get('status') == 'done' for n in s['core']) and not s.get('hold')
    man['n92_snapshot_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    man['updated_sections'] = None  # n92 refreshes every section's figure
    man_path.write_text(json.dumps(man, indent=2))
    print(json.dumps({'snapshot': man['n92_snapshot_utc'], 'ledger_last_id': man['ledger_last_id'],
                      'final_blocks': [b['id'] for b in man['blocks'] if b['final']]}))


if __name__ == '__main__':
    main()
