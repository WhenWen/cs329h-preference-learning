"""Strict, resolved-only and stable-slow counts for the 48 first-launch n16c dynamics arms (r9021-r9068),
read from their stores (gs://, cpu pool). The pooled totals are reported per selection list (pooled / single-order)."""
import json
import os
from pathlib import Path

from google.cloud import storage

from sim.n16c.dyncount import count_cells


def main():
    out = Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)
    arms = json.loads((Path(__file__).parent / 'data' / 'dyn_stores_first_launch.json').read_text())
    client = storage.Client(); per = []; missing = []
    for i, a in enumerate(arms):
        bucket, prefix = a['store'][5:].split('/', 1)
        b = client.bucket(bucket)
        blob = b.blob(prefix + '/keep/run/cells.jsonl'); sel = b.blob(prefix + '/keep/run/n16c_selection.json')
        if not blob.exists(): missing.append(a['run']); continue
        rows = [json.loads(l) for l in blob.download_as_text().splitlines() if l.strip()]
        selection = json.loads(sel.download_as_text())[a['rank']] if sel.exists() else None
        per.append(dict(a, selection=selection, **count_cells(rows)))
        with (out / 'progress.jsonl').open('a') as f: f.write(json.dumps(dict(fraction=(i + 1) / len(arms), metrics=dict(arms_read=len(per)))) + '\n')
    if missing: raise SystemExit(f'missing cells for {missing}')
    (out / 'per_arm_counts.json').write_text(json.dumps(per, indent=1))
    tot = {}
    for name, sub in (('all', per), ('pooled', [p for p in per if p['rank'] < 24]), ('single_order', [p for p in per if p['rank'] >= 24])):
        s = {k: sum(p[k] for p in sub) for k in ('n_small', 'n_agree', 'n_resolved', 'n_agree_resolved', 'n_unresolved', 'n_stable_slow', 'n_sign_unresolved_slow', 'n_unstable_unresolved', 'n_definite_unstable_small')}
        s['strict'] = s['n_agree'] / s['n_small']; s['resolved_only'] = s['n_agree_resolved'] / s['n_resolved']
        s['matrices'] = len(sub); tot[name] = s
    metrics = dict(label_agreement=tot['all']['strict'], label_agreement_resolved=tot['all']['resolved_only'],
                   **{f'{n}_{k}': v for n, s in tot.items() for k, v in s.items()})
    state = dict(exploitability_E0=None, regularized_gap_Etau=None, max_real_eigenvalue=None, oscillation_amplitude=None, cyclic_share_kappa=None,
                 scope='first-launch selected AlpacaEval matrices (not prevalence); counts pooled over cells, not averaged over arms')
    (out / 'result.json').write_text(json.dumps(dict(metrics=metrics, state=state, cost=0., tracking_url=None), indent=1))
    print(json.dumps(metrics, indent=1))


if __name__ == '__main__':
    main()
