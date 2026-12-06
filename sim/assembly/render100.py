"""Closing pass on CPU, after the complete n99 render and regression suite."""
import json
import os
from pathlib import Path
from closing100 import closing_rows

HERE = Path(__file__).resolve().parent


def main():
    out = Path(os.environ['LOOP_RUN_DIR'])
    results = out / 'results'
    nodes = json.loads((HERE / 'inputs/n93/node_status.json').read_text())
    rows = closing_rows(nodes)
    gate_path = results / 'n93-readiness.json'
    gate = json.loads(gate_path.read_text())
    # Fail closed if an earlier renderer accidentally drops a closing dependency.
    for row in rows:
        if not row['final']:
            line = f"{row['node']}: {row['status']}"
            if line not in gate['blockers']:
                gate['blockers'].append(line)
    required = ['n99-assembly.md', 'n99-n23-groups.json', 'n97-dataset-by-test.json',
                'n97-target-bias.json', 'n93-predictions.json', 'n93-block-status.json']
    for name in required:
        if not (results / name).is_file():
            raise RuntimeError('Required closing artifact missing: ' + name)
    for extension in ('png', 'pdf'):
        if not (out / 'figures' / ('n99-pooled-four-groups.' + extension)).is_file():
            raise RuntimeError('Required four-group figure missing: ' + extension)
    gate['ready'] = not gate['blockers']
    gate['closing_nodes'] = rows
    gate['owner_review_must_remain_open'] = not gate['ready']
    gate_path.write_text(json.dumps(gate, indent=2))
    (results / 'n100-closing-status.json').write_text(json.dumps(gate, indent=2))
    sections = json.loads((results / 'n93-block-status.json').read_text())
    final_count = sum(r['final'] for r in sections)
    result_path = out / 'result.json'
    result = json.loads(result_path.read_text())
    result['metrics'].update(sections_final=final_count, ready=gate['ready'],
                             closing_nodes_final=sum(r['final'] for r in rows),
                             closing_nodes_required=len(rows), n100_blockers=len(gate['blockers']))
    result['state'].update(n100_closing_nodes=rows, n100_after_cutoff=True,
                           n100_lifecycle='complete' if gate['ready'] else 'active: await source events without reserving compute')
    result_path.write_text(json.dumps(result, indent=2, allow_nan=False))
    lines = ['## N100 closing assembly (after the 05:15 PST cutoff)', '',
             f'DERIVED bookkeeping: {final_count} of 16 blocks final; '
             f"{sum(r['final'] for r in rows)} of 5 closing nodes have terminal owner outcomes. "
             'Counts are numbers of sections and nodes, respectively; neither is a scientific agreement rate.', '',
             '**READY eligibility:** ' + ('met; publication creates READY.' if gate['ready'] else 'not met. The assembly node remains active.'), '',
             '| node | owner status | final |', '|---|---|---|']
    lines += [f"| {r['node']} | {r['status']} | {'yes' if r['final'] else 'no'} |" for r in rows]
    lines += ['', '[Closing gate and owner outcomes](n100-closing-status.json).', '',
              'Measured values, denominators and aggregation remain in the linked real-data, target-bias and prediction tables. '
              'All q0083–q0089 corrections remain in the n99 section. The four-group n23 figure describes local-stability agreement; '
              'its local-growth rule uses the predicted sign and does not independently validate sustained nonlinear fates. '
              'Frozen scores and the 05:15 snapshot are unchanged.']
    for r in rows:
        if r['owner_outcome']:
            lines += ['', f"### {r['node']} owner outcome ({r['status']})", '', r['owner_outcome']]
    lines += ['', 'An owner may finalize with measured evidence and an explicitly named missing part. '
              'A failed arm, elapsed time, or missing reader alone never establishes that the owner cannot finish. '
              'No waiting CPU or accelerator is allocated between source events.', '',
              'Confidence: above 99% in the deterministic copied counts conditional on the frozen definitions and source checks; '
              'this is not a probability of population-wide convergence. No repeat seed was used.']
    (results / 'n100-assembly.md').write_text('\n'.join(lines) + '\n')
    with (out / 'progress.jsonl').open('a') as f:
        f.write(json.dumps({'fraction': 1, 'metrics': {'sections_final': final_count, 'ready': gate['ready']}}) + '\n')
    print(json.dumps(result['metrics'], sort_keys=True))


if __name__ == '__main__':
    main()
