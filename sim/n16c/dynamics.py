"""n16c dynamics: run the unchanged n16b driver on the most cyclic single-order or judge-pooled matrix.

Selection is deterministic from the frozen snapshot (sim.n16c.core.candidates): the 24 most cyclic equal-weight
soft judge pools and the 24 most cyclic fp32 single-order judge matrices, at most one per prompt in each list,
ranked by (no weak Condorcet winner at 1e-3, robust cycle, robust triads, Hodge kappa). These are selected cases,
not prevalence. `--rank k` runs the k-th; the n16b driver writes result.json, cells and fixed points.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from sim.n16c import core


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rank', type=int, required=True)
    ap.add_argument('--tau-indices', type=int, nargs='+', default=list(range(13)))
    ap.add_argument('--workers', type=int, default=os.cpu_count()); ap.add_argument('--chips', type=int, default=8)
    ap.add_argument('--cell-seconds', type=float, default=30.)
    ap.add_argument('--mode', default='all', choices=('all', 'mt', 'q35'))
    args = ap.parse_args()
    out = Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)
    items, sha = core.load(); chosen = core.candidates(items, args.mode)
    if args.rank >= len(chosen): raise SystemExit(f'only {len(chosen)} candidates')
    c = chosen[args.rank]
    label = f"n16c:{args.mode}:{c['kind']}:{c['group']}:{c['rule']}"
    record = dict(source_run='+'.join(c['runs']), source_sha256=sha, judge=label, id=c['id'], dataset=c['dataset'], models=c['models'],
                  n16c=dict(kind=c['kind'], group=c['group'], rule=c['rule'], judges=c['judges'], rank=args.rank, mode=args.mode,
                            selection_stats={k: c[k] for k in c if k not in ('P', 'first', 'reverse', 'models', 'runs', 'judges')}),
                  matrices=dict(logit_average=c['P'].tolist(), first=c['first'].tolist(), reverse=c['reverse'].tolist()))
    src = out / 'n16c_source.json'; src.write_text(json.dumps([record]))
    (out / 'n16c_selection.json').write_text(json.dumps([dict(rank=i, kind=x['kind'], dataset=x['dataset'], id=x['id'], group=x['group'], rule=x['rule'],
                                                              **{k: x[k] for k in ('no_condorcet', 'no_weak_condorcet_robust', 'cycle_robust', 'triads_robust', 'cyclic_share_kappa')})
                                                         for i, x in enumerate(chosen)], indent=1))
    env = dict(os.environ, N16B_SOURCES=str(src))
    cmd = [sys.executable, '-m', 'sim.n16b.driver', '--index', '0', '--tau-indices', *map(str, args.tau_indices),
           '--workers', str(args.workers), '--chips', str(args.chips), '--cell-seconds', str(args.cell_seconds)]
    r = subprocess.run(cmd, env=env)
    if r.returncode: raise SystemExit(r.returncode)
    res = json.loads((out / 'result.json').read_text())
    from sim.n16c.dyncount import count_cells
    cells = [json.loads(l) for l in (out / 'cells.jsonl').read_text().splitlines() if l.strip()]
    counts = count_cells(cells)
    res['metrics'].update({k: v for k, v in counts.items() if k != 'unresolved_by'})
    res['state']['unresolved_by'] = counts['unresolved_by']
    res['state'].update(n16c_mode=args.mode, n16c_rank=args.rank, mode=args.mode, n16c_kind=c['kind'], n16c_group=c['group'], n16c_rule=c['rule'], n16c_dataset=c['dataset'],
                        n16c_no_weak_condorcet_robust=c['no_weak_condorcet_robust'], n16c_selected_scope='selected most-cyclic case, not prevalence')
    (out / 'result.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
