"""n92 CPU pass: campaign theorem-cell label agreement (strict and resolved-only), prediction table,
block status table and one agreement figure. Runs after render.py on a compute host; reads only committed inputs."""
import collections, json, math, os, pathlib, re, time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
INPUT = HERE / 'inputs'
N92 = INPUT / 'n92'
STATE = ['exploitability_E0', 'regularized_gap_Etau', 'max_real_eigenvalue', 'oscillation_amplitude', 'cyclic_share_kappa']
SKIP = re.compile(r'control|receipt|smoke|preflight|quick|check|final-read|(^|-)qual|audit|known', re.I)
SKIP_N03 = re.compile(r'receipt|smoke|preflight|quick|check|(^|-)qual|audit', re.I)  # f5-bt-*-control arms are the F5 BT cells of prediction 3


def num(m, k):
    v = m.get(k)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


# Each rule maps one arm's metrics to (cells, strict matches, resolved cells, resolved matches) or None.
def rule_n01(m):
    n = num(m, 'trajectory_count'); s = num(m, 'label_agreement_slow_lower'); slow = num(m, 'slow_share')
    if None in (n, s, slow): return None
    n /= 2; k = round(s * n); res = round(n * (1 - slow))
    return n, k, res, k


def rule_lower_upper(strict_key, upper_key, nkey):
    def f(m):
        n = num(m, nkey); s = num(m, strict_key); u = num(m, upper_key)
        if None in (n, s, u): return None
        k = round(s * n); res = n - round((u - s) * n)
        return n, k, res, k
    return f


def rule_n02(m):
    n = num(m, 'n_flow_cells'); s = num(m, 'label_agreement_strict')
    if None in (n, s): return None
    unres = sum(num(m, x) or 0 for x in ('n_slow', 'n_timeout', 'n_cell_errors'))
    k = round(s * n)
    return n, k, n - unres, k


def rule_n04(m):
    n = num(m, 'cells'); s = num(m, 'label_agreement'); u = num(m, 'unresolved_trajectories') or 0
    if None in (n, s): return None
    k = round(s * n)
    return n, k, n - u, k


def rule_strict_resolved(nkey, skey, rkey):
    def f(m):
        n = num(m, nkey); s = num(m, skey); r = num(m, rkey)
        if None in (n, s): return None
        k = round(s * n)
        if r is None or r <= 0: return n, k, None, None
        res = min(n, round(k / r)) if k else n
        return n, k, res, k
    return f


def rule_n06(m):
    la = num(m, 'label_agreement'); n = num(m, 'n_cells')
    if n is not None:
        t = num(m, 'n_cells_timeout') or 0; res = n - t
    else:  # grid arms: trajectories with a coverage share
        n = num(m, 'n_trajectories'); cov = num(m, 'coverage')
        if n is None or cov is None: return None
        res = round(n * cov)
    if la is None: return None
    k = round(la * res)  # label_agreement is over cells that finished (coverage = 1 - timeout/n)
    return n, k, res, k


def rule_n14(m):
    n = num(m, 'n_cells'); s = num(m, 'label_agreement_strict')
    if None in (n, s): return None
    k = round(s * n); res = n - (num(m, 'n_slow') or 0) - (num(m, 'n_truncated') or 0)
    return n, k, res, k


def rule_real(m):  # n11, n17: label_agreement over non-slow cells, label_agreement_lower strict
    ns = num(m, 'cells_small_nonslow'); sl = num(m, 'cells_small_slow'); la = num(m, 'label_agreement')
    if None in (ns, sl, la): return None
    k = round(la * ns)
    return ns + sl, k, ns, k


def rule_n16b(m):
    n = num(m, 'n_small'); k = num(m, 'n_agree'); u = num(m, 'n_unresolved') or 0
    if None in (n, k): return None
    return n, k, n - u, k


def rule_n15(m):
    n = num(m, 'n_labeled'); la = num(m, 'label_agreement'); slow = num(m, 'n_slow') or 0
    if None in (n, la): return None
    k = round(la * n)
    return n + slow, k, n, k


RULES = {  # node: (block, class, rule, dedupe key)
    'n01': ('1', 'grid', rule_n01, None),
    'n02': ('2', 'grid', rule_n02, None),
    'n03': ('3', 'grid', rule_lower_upper('label_agreement', 'label_agreement_upper', 'spectral_cell_count'), None),
    'n04': ('4', 'grid', rule_n04, None),
    'n04c': ('4', 'extension', rule_strict_resolved('n_cells', 'label_agreement', 'label_agreement_resolved'), None),
    'n06': ('6', 'grid', rule_n06, None),
    'n13': ('1', 'extension', rule_strict_resolved('trajectories', 'label_agreement', 'resolved_label_agreement'), None),
    'n14': ('6', 'extension', rule_n14, None),
    'n15': ('6', 'extension', rule_n15, None),
    'n11': ('11', 'real', rule_real, None),
    'n16b': ('R5', 'real', rule_n16b, None),
    'n17': ('R6', 'real', rule_real, lambda arm: re.sub(r'-r\d+$', '', arm)),
}


def latest(rows, node, key=None):
    by = {}
    for r in rows:
        if r['node'] == node:
            by[(key or (lambda a: a))(r['arm'])] = r
    skip = SKIP_N03 if node == 'n03' else SKIP
    return [r for r in by.values() if r['status'] == 'done' and not r['flags'] and not skip.search(r['arm'] or '')]


def check_logic():
    assert rule_n01({'trajectory_count': 250, 'label_agreement_slow_lower': 1.0, 'slow_share': 0.0}) == (125, 125, 125, 125)
    assert rule_n06({'n_cells': 100, 'label_agreement': 0.9, 'n_cells_timeout': 10}) == (100, 81, 90, 81)
    assert rule_real({'cells_small_nonslow': 67, 'cells_small_slow': 65, 'label_agreement': 1.0}) == (132, 67, 67, 67)
    assert rule_lower_upper('a', 'u', 'n')({'a': .8, 'u': 1.0, 'n': 10}) == (10, 8, 8, 8)
    assert rule_strict_resolved('n', 's', 'r')({'n': 396, 's': 170 / 396, 'r': 1.0}) == (396, 170, 170, 170)
    assert rule_n16b({'n_small': 380, 'n_agree': 312, 'n_unresolved': 68}) == (380, 312, 312, 312)
    assert rule_n06({'n_trajectories': 4800, 'coverage': 1.0, 'label_agreement': 0.5}) == (4800, 2400, 4800, 2400)
    assert rule_n14({'n_cells': 625, 'label_agreement_strict': 0.9344, 'n_slow': 2, 'n_truncated': 41}) == (625, 584, 582, 584)


def main():
    t0 = time.monotonic(); check_logic()
    out = pathlib.Path(os.environ['LOOP_RUN_DIR']); res_dir = out / 'results'; fig_dir = out / 'figures'
    res_dir.mkdir(parents=True, exist_ok=True); fig_dir.mkdir(exist_ok=True)
    rows = json.loads((INPUT / 'ledger.json').read_text())
    nodes = json.loads((N92 / 'node_status.json').read_text())
    spec = json.loads((HERE / 'blocks92.json').read_text())
    manifest = json.loads((INPUT / 'manifest.json').read_text())
    with (out / 'progress.jsonl').open('a') as h: h.write(json.dumps({'fraction': 0.1, 'metrics': {}}) + '\n')

    # Campaign agreement over theorem cells (q0041). Judge-human agreement and static statistics excluded.
    per_arm, skipped = [], []
    for node, (block, cls, rule, key) in RULES.items():
        for r in latest(rows, node, key):
            got = rule(r['metrics'] or {})
            if got is None:
                skipped.append({'run': r['id'], 'node': node, 'arm': r['arm'], 'reason': 'no explicit denominator fields'}); continue
            n, k, res, kres = got
            adjusted = False
            if res is not None and k <= n and res < k:
                # The arm's unresolved count exceeds its non-matches (it counts large starts or matched slow cells).
                # Strict already counts unresolved small starts as misses, so they are a subset of the n - k misses.
                res, kres, adjusted = k, k, True
            if n <= 0 or k > n or (res is not None and (res > n or kres > res)):
                skipped.append({'run': r['id'], 'node': node, 'arm': r['arm'], 'reason': f'inconsistent counts {got}'}); continue
            per_arm.append({'run': r['id'], 'node': node, 'arm': r['arm'], 'block': block, 'class': cls,
                            'cells': n, 'strict_matches': k, 'resolved_cells': res, 'resolved_matches': kres, 'resolved_adjusted': adjusted})

    def pool(sel):
        n = sum(a['cells'] for a in sel); k = sum(a['strict_matches'] for a in sel)
        rs = [a for a in sel if a['resolved_cells'] is not None]
        rn = sum(a['resolved_cells'] for a in rs); rk = sum(a['resolved_matches'] for a in rs)
        return {'arms': len(sel), 'resolved_adjusted_arms': sum(a['resolved_adjusted'] for a in sel), 'cells': n, 'strict_matches': k, 'strict': k / n if n else None,
                'resolved_cells': rn, 'resolved_matches': rk, 'resolved_only': rk / rn if rn else None}

    groups = collections.OrderedDict()
    for a in per_arm: groups.setdefault((a['block'], a['node'], a['class']), []).append(a)
    by_node = [dict(block=b, node=n, cls=c, **pool(v)) for (b, n, c), v in groups.items()]
    campaign = {
        'frozen_grid_theorem_cells': pool([a for a in per_arm if a['class'] == 'grid']),
        'with_derived_extensions': pool([a for a in per_arm if a['class'] in ('grid', 'extension')]),
        'real_P_dynamics': pool([a for a in per_arm if a['class'] == 'real']),
        'all_theorem_cells': pool(per_arm),
        'by_node': by_node, 'skipped_arms': skipped,
        'definition': ('Pooled over the latest done, unflagged production arm per arm name (controls, smokes, checks, receipts '
                       'excluded; R6 replicate rounds of one weighting counted once). Strict counts unresolved or slow cells as '
                       'non-matches; resolved-only drops them. Small starts only where an arm reports both starts. Excludes '
                       'sampled-label and neural arms (blocks 7, 8), judge-human agreement (R5) and static real-data statistics. '
                       'Denominators are cells as each arm reports them; arms without explicit counts are listed as skipped. Where an arm\'s unresolved '
                       'count exceeds its non-matches (it counts large-start or matched slow trajectories), resolved cells = strict matches '
                       '(unresolved small starts are a subset of the misses); such arms are counted in resolved_adjusted_arms.')}
    (res_dir / 'n92-campaign-agreement.json').write_text(json.dumps(campaign, indent=1))

    # Block status.
    status = []
    for b in spec['blocks']:
        mb = next(x for x in manifest['blocks'] if x['id'] == b['id'])
        core = {n: nodes.get(n, {}).get('status') for n in b['core']}
        ext = {n: nodes.get(n, {}).get('status') for n in b['ext']}
        open_ext = [n for n, s in ext.items() if s in ('running', 'launching', 'reading', 'queued')]
        status.append({'block': b['id'], 'title': mb['title'], 'final': all(s == 'done' for s in core.values()) and not b.get('hold'), 'hold': b.get('hold'),
                       'core': core, 'extensions': ext, 'open_extensions': open_ext,
                       'arms_done': mb.get('done'), 'arms_total': mb.get('total'), 'counts': mb.get('counts')})
    (res_dir / 'n92-block-status.json').write_text(json.dumps(status, indent=1))
    final_n = sum(s['final'] for s in status)

    # Prediction table: prereg 1-6 (curated) + every node prediction (plan) with scored outcome.
    scored = {}
    for line in (N92 / 'scored_predictions.jsonl').read_text().splitlines():
        try: q = json.loads(line)
        except ValueError: continue
        scored[(q['node'], q['id'])] = q
    manual = {m['id']: m for m in spec['manual_scores']}
    plan_preds = json.loads((N92 / 'plan_predictions.json').read_text())['predictions']
    ledger_by_node = collections.defaultdict(list)
    for r in rows:
        if r['status'] == 'done': ledger_by_node[r['node']].append(r['id'])
    node_rows = []
    for q in plan_preds:
        s = scored.get((q['node'], q['id']))
        st = nodes.get(q['node'], {}).get('status')
        if q['id'] in manual:  # owner-read verdicts override the program's raw scoring
            verdict = manual[q['id']]['verdict']; measured = manual[q['id']]['measured']
        elif s and s.get('held') is not None:
            verdict = 'held' if s['held'] else 'failed'; measured = s.get('measured')
        elif st in (None, 'pending', 'deferred'):
            verdict = 'not run (branch not taken)' if st == 'pending' else 'pending'; measured = None
        else:
            verdict = 'pending' if st != 'done' else 'unscored (metric missing)'; measured = None
        runs = ledger_by_node.get(q['node'], [])
        node_rows.append({'node': q['node'], 'id': q['id'], 'claim': f"{q['metric']} {q['op']} {q['value']}", 'p': q.get('p'),
                          'verdict': verdict, 'measured': measured, 'node_status': st,
                          'runs': (f"{runs[0]}-{runs[-1]} ({len(runs)} done)" if len(runs) > 2 else ', '.join(runs)) or 'none'})
    table = {'prereg': spec['prereg_rows'], 'node_predictions': node_rows, 'owner_predictions': spec['owner_predictions']}
    (res_dir / 'n92-predictions.json').write_text(json.dumps(table, indent=1, default=str))
    with (out / 'progress.jsonl').open('a') as h: h.write(json.dumps({'fraction': 0.6, 'metrics': {'sections_final': final_n}}) + '\n')

    # Markdown fragment for SUMMARY.md.
    def f(x): return 'n/a' if x is None else (f'{x:.4f}' if isinstance(x, float) else str(x))
    def fmt_pool(p): return (f"strict {p['strict_matches']}/{p['cells']:.0f} = {f(p['strict'])} | resolved-only "
                             f"{p['resolved_matches']}/{p['resolved_cells']:.0f} = {f(p['resolved_only'])} ({p['arms']} arms)")
    md = [f"### Campaign label_agreement (theorem cells only, q0041)\n",
          f"- Frozen-grid theorem cells (blocks 1, 2, 3, 4, 6): {fmt_pool(campaign['frozen_grid_theorem_cells'])}",
          f"- With derived extensions (n04c, n13, n14, n15): {fmt_pool(campaign['with_derived_extensions'])}",
          f"- Dynamics on real preference matrices (n11 Arena, n16b R5, n17 R6): {fmt_pool(campaign['real_P_dynamics'])}",
          f"- All theorem cells: {fmt_pool(campaign['all_theorem_cells'])}",
          f"\n{campaign['definition']} Skipped arms: {len(skipped)}. Per-node table: `n92-campaign-agreement.json`.\n",
          "| block | node | class | arms | strict | resolved-only |", "|---|---|---|---|---|---|"]
    for r in by_node:
        md.append(f"| {r['block']} | {r['node']} | {r['cls']} | {r['arms']} | {r['strict_matches']}/{r['cells']:.0f} = {f(r['strict'])} | "
                  f"{r['resolved_matches']}/{r['resolved_cells']:.0f} = {f(r['resolved_only'])} |")
    md += [f"\n### Block status ({final_n} of 15 final)\n", "| block | status | core nodes | open extensions | ledger arms done/submitted |", "|---|---|---|---|---|"]
    for s in status:
        md.append(f"| {s['block']} | {'final' if s['final'] else ('partial (held open: ' + s['hold'] + ')' if s.get('hold') else 'partial')} | {', '.join(f'{k}: {v}' for k, v in s['core'].items())} | "
                  f"{', '.join(s['open_extensions']) or '-'} | {s['arms_done']}/{s['arms_total']} |")
    md += ["\n### Predictions: preregistered (1-6)\n", "| # | prediction | verdict | evidence | runs |", "|---|---|---|---|---|"]
    for r in spec['prereg_rows']:
        md.append(f"| {r['id']} | {r['text']} | {r['verdict']} | {r['evidence']} | {r['runs']} |")
    md += ["\n### Predictions: plan nodes, including the added R5-R7 (n16-n18)\n", "| node | id | claim | prior p | verdict | measured | runs |", "|---|---|---|---|---|---|---|"]
    for r in node_rows:
        if r['verdict'].startswith('not run'): continue
        md.append(f"| {r['node']} | {r['id']} | {r['claim']} | {r['p']} | {r['verdict']} | {f(r['measured'])} | {r['runs']} |")
    md.append("\nOwner-level R6/R7 predictions from the dated amendments (verdicts come from the owners' reads; pending here): " +
              '; '.join(f"{o['id']} ({o['text']})" for o in spec['owner_predictions']) + '.')
    md.append(f"\nNode predictions on branches never taken (not run): {sum(r['verdict'].startswith('not run') for r in node_rows)}.")
    (res_dir / 'n92-assembly.md').write_text('\n'.join(md) + '\n')

    # Figure: strict vs resolved-only per node (Okabe-Ito blue/vermillion, as the campaign's other figures).
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    lab = [f"{r['block']} {r['node']} ({r['cls']})" for r in by_node]
    y = range(len(by_node)); h = 0.38
    fig, ax = plt.subplots(figsize=(6.2, 0.32 * len(by_node) + 1.2))
    ax.barh([i - h / 2 for i in y], [r['strict'] or 0 for r in by_node], height=h, color='#0072B2', label='strict (unresolved = miss)')
    ax.barh([i + h / 2 for i in y], [r['resolved_only'] or 0 for r in by_node], height=h, color='#D55E00', label='resolved-only')
    ax.set_yticks(list(y), lab); ax.invert_yaxis(); ax.set_xlim(0, 1.0); ax.set_xlabel('Label agreement with theory (share of cells)')
    ax.axvline(0.95, color='#777777', lw=0.8, ls='--'); ax.grid(axis='x', color='#DDDDDD', lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc='lower left', fontsize=8, frameon=False, bbox_to_anchor=(0, 1.0), ncol=2)
    fig.tight_layout()
    for ext in ('png', 'pdf'): fig.savefig(fig_dir / f'n92-campaign-agreement.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)

    # Merge with render.py's result.json.
    prev = json.loads((out / 'result.json').read_text()) if (out / 'result.json').exists() else {'metrics': {}}
    g = campaign['frozen_grid_theorem_cells']; al = campaign['all_theorem_cells']
    metrics = dict(prev.get('metrics', {}))
    metrics.update({'sections_final': final_n, 'sections_present': 15, 'label_agreement': al['strict'],
                    'label_agreement_resolved_only': al['resolved_only'], 'label_agreement_grid_strict': g['strict'],
                    'label_agreement_grid_resolved_only': g['resolved_only'], 'theorem_cells': al['cells'],
                    'theorem_arms': al['arms'], 'skipped_arms': len(skipped), 'ready': final_n == 15,
                    'figure_pairs': len(list(fig_dir.glob('*.png')))})
    result = {'metrics': metrics, 'state': {k: None for k in STATE}, 'cost': 0.0, 'tracking_url': '',
              'snapshot_utc': manifest.get('n92_snapshot_utc'), 'ledger_last_id': manifest.get('ledger_last_id'),
              'state_note': 'Assembly only; no dynamics simulated. Per-arm states are in the block tables.',
              'cpu_wall_seconds': time.monotonic() - t0}
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    with (out / 'progress.jsonl').open('a') as h: h.write(json.dumps({'fraction': 1.0, 'metrics': {'sections_final': final_n}}) + '\n')
    print(json.dumps(result['metrics']))
    if not per_arm: raise SystemExit('no theorem-cell arms found')


if __name__ == '__main__':
    main()
