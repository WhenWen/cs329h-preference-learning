"""n93 CPU pass: campaign theorem-cell label agreement (strict and resolved-only), prediction table,
block status table and one agreement figure. Runs after render.py on a compute host; reads only committed inputs."""
import gzip, collections, json, math, os, pathlib, re, time
from readiness import readiness
from closing100 import node_closed
from cell_audit93 import counts as cell_counts
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
INPUT = HERE / 'inputs'
N93 = INPUT / 'n93'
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
    # Misnamed source strict is resolved-only; global slow counts mix maps and starts.
    if any(num(m, x) for x in ('n_slow', 'n_timeout', 'n_cell_errors')): return None
    k = round(s * n)
    return n, k, n, k


def rule_n04(m):
    n = num(m, 'cells'); s = num(m, 'label_agreement_all_cells')
    if None in (n, s): return None
    k = round(s * n)
    # Unresolved count includes BOTH starts; it cannot identify resolved small starts.
    resolved = num(m, 'strict_cells') if num(m, 'unresolved_trajectories') == 0 else None
    return n, k, resolved, k if resolved is not None else None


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
    # Grid score counts trajectories. Search score also counts trajectories, but its
    # n_cells/n_cells_timeout count matrix-temperature cases, with varying retry starts.
    # Keep search evidence separate until its planned label denominator is audited.
    n = num(m, 'n_trajectories'); cov = num(m, 'coverage'); la = num(m, 'label_agreement')
    if None in (n, cov, la): return None
    res = round(n * cov)
    return n, round(la * res), res, round(la * res)


def rule_n14(m):
    return rule_lower_upper('label_agreement_strict', 'label_agreement_loose', 'n_cells')(m)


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
    'n03': ('3', 'grid', rule_lower_upper('label_agreement', 'label_agreement_upper', 'trajectory_count'), None),
    'n04': ('4', 'grid', rule_n04, None),
    'n04c': ('4', 'extension', rule_strict_resolved('n_cells', 'label_agreement', 'label_agreement_resolved'), None),
    'n06': ('6', 'extension', rule_n06, None),
    'n13': ('1', 'extension', rule_strict_resolved('trajectories', 'label_agreement', 'resolved_label_agreement'), None),
    'n14': ('6', 'extension', rule_n14, None),
    'n15': ('6', 'extension', rule_n15, None),
    'n11': ('11', 'real', rule_real, None),
    'n16b': ('R5', 'real', rule_n16b, None),
    'n17': ('R6', 'real', rule_real, None),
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
    assert rule_n06({'n_cells': 100, 'label_agreement': 0.9, 'n_cells_timeout': 10}) is None
    assert rule_real({'cells_small_nonslow': 67, 'cells_small_slow': 65, 'label_agreement': 1.0}) == (132, 67, 67, 67)
    assert rule_lower_upper('a', 'u', 'n')({'a': .8, 'u': 1.0, 'n': 10}) == (10, 8, 8, 8)
    assert rule_strict_resolved('n', 's', 'r')({'n': 396, 's': 170 / 396, 'r': 1.0}) == (396, 170, 170, 170)
    assert rule_n16b({'n_small': 380, 'n_agree': 312, 'n_unresolved': 68}) == (380, 312, 312, 312)
    assert rule_n06({'n_trajectories': 4800, 'coverage': 1.0, 'label_agreement': 0.5}) == (4800, 2400, 4800, 2400)
    assert rule_n14({'n_cells': 625, 'label_agreement_strict': 0.9344, 'label_agreement_loose': 1.0}) == (625, 584, 584, 584)


def safe_counts(got):
    n, k, res, kres = got
    inconsistent = res is not None and (res < k or kres > res or res > n)
    if inconsistent:
        res = kres = None  # Never invent a perfect resolved score from incompatible denominators.
    return n, k, res, kres, inconsistent


def main():
    t0 = time.monotonic(); check_logic()
    out = pathlib.Path(os.environ['LOOP_RUN_DIR']); res_dir = out / 'results'; fig_dir = out / 'figures'
    res_dir.mkdir(parents=True, exist_ok=True); fig_dir.mkdir(exist_ok=True)
    rows = json.loads(gzip.decompress((INPUT / 'ledger.json.gz').read_bytes()))
    nodes = json.loads((N93 / 'node_status.json').read_text())
    spec = json.loads((HERE / 'blocks93.json').read_text())
    manifest = json.loads((INPUT / 'manifest.json').read_text())
    with (out / 'progress.jsonl').open('a') as h: h.write(json.dumps({'fraction': 0.72, 'metrics': {}}) + '\n')

    from assembly_audit93 import audit as assembly_audit
    assembly_audit(INPUT/'rescore',res_dir)

    # Campaign agreement over theorem cells (q0041). Judge-human agreement and static statistics excluded.
    per_arm, skipped = [], []
    audited = cell_counts(INPUT / 'cells')
    (res_dir / 'n93-cell-counts.json').write_text(json.dumps(audited, indent=1))
    for node, (block, cls, rule, key) in RULES.items():
        for r in latest(rows, node, key):
            got = audited.get(r['id']) or rule(r['metrics'] or {})
            if got is None:
                skipped.append({'run': r['id'], 'node': node, 'arm': r['arm'], 'reason': ('search score counts trajectories but available denominator counts cases' if node == 'n06' and 'n_cells' in r['metrics'] else 'no explicit compatible denominator fields')}); continue
            n, k, res, kres, adjusted = safe_counts(got)
            if n <= 0 or k > n or (res is not None and (res > n or kres > res)):
                skipped.append({'run': r['id'], 'node': node, 'arm': r['arm'], 'reason': f'inconsistent counts {got}'}); continue
            per_arm.append({'run': r['id'], 'node': node, 'arm': r['arm'], 'block': block, 'class': ('grid' if node == 'n06' and 'n_trajectories' in (r['metrics'] or {}) else cls),
                            'cells': n, 'strict_matches': k, 'resolved_cells': res, 'resolved_matches': kres, 'resolved_adjusted': adjusted})

    # --dyn-ranks is a different matrix rank, not a repeat: keep each R6 rN shard.
    recovery_file=INPUT/'rescore/r7166-summary.json'
    if recovery_file.exists():
        recovered=json.loads(recovery_file.read_text())
        original=[a for a in per_arm if a['node']=='n16b']
        assert sum(a['cells'] for a in original)==recovered['n']
        per_arm=[a for a in per_arm if a['node']!='n16b']
        per_arm.append(dict(run='r7166',node='n16b',arm='audited recovery join',block='R5',
            **{'class':'real'},cells=recovered['n'],strict_matches=recovered['agree'],
            resolved_cells=recovered['n']-recovered['unresolved'],resolved_matches=recovered['agree'],
            resolved_adjusted=False,source_arms=len(original)))

    def pool(sel):
        n = sum(a['cells'] for a in sel); k = sum(a['strict_matches'] for a in sel)
        rs = [a for a in sel if a['resolved_cells'] is not None]
        rn = sum(a['resolved_cells'] for a in rs); rk = sum(a['resolved_matches'] for a in rs)
        return {'arms': sum(a.get('source_arms',1) for a in sel), 'resolved_adjusted_arms': sum(a['resolved_adjusted'] for a in sel), 'cells': n, 'strict_matches': k, 'strict': k / n if n else None,
                'resolved_coverage_cells': sum(a['cells'] for a in rs), 'resolved_unavailable_cells': sum(a['cells'] for a in sel if a['resolved_cells'] is None), 'resolved_cells': rn, 'resolved_matches': rk, 'resolved_only': rk / rn if rn else None}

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
                       'excluded; R6 distinct --dyn-ranks matrices retained). Strict counts unresolved or slow cells as '
                       'non-matches; resolved-only drops them. n03 scores both starts (source mean over trajectory_count); n13 multistart and n06 grid trajectories also retain their own units. Other nodes use the documented small-start score. Excludes '
                       'sampled-label and neural arms (blocks 7, 8), judge-human agreement (R5) and static real-data statistics. '
                       'n02/n04 ambiguous aggregate counts are reconstructed from archived original cell tables (n93-cell-counts.json); missing raw rows are explicitly skipped. n04 marginal cells remain strict misses. n06 search remains separate because planned trajectory counts are unavailable. Denominators follow each original arm metric and are not independent observations. Incompatible resolved counts are omitted from the resolved-only pool, never clamped to perfect agreement. The JSON lists omitted cells and provisional metric-derived denominators; the n16b original denominator is independently audited. The r7166 recovery join replaces the original n16b counts once; nonlinear explanation scores and judge-human agreement are not added as duplicate original cells.')}
    (res_dir / 'n93-campaign-agreement.json').write_text(json.dumps(campaign, indent=1))

    # Block status.
    status = []
    for b in spec['blocks']:
        mb = next(x for x in manifest['blocks'] if x['id'] == b['id'])
        core = {n: nodes.get(n, {}).get('status') for n in b['core']}
        ext = {n: nodes.get(n, {}).get('status') for n in b['ext']}
        open_ext = [n for n, s in ext.items() if s not in ('done', None) and (s != 'pending' or n in spec.get('required_followups', []))]
        status.append({'block': b['id'], 'title': mb['title'], 'final': all(node_closed(n, nodes.get(n, {})) for n in core) and not b.get('hold'), 'hold': b.get('hold'), 'limitation': b.get('limitation'),
                       'core': core, 'extensions': ext, 'open_extensions': open_ext,
                       'arms_done': mb.get('done'), 'arms_total': mb.get('total'), 'counts': mb.get('counts')})
    (res_dir / 'n93-block-status.json').write_text(json.dumps(status, indent=1))
    final_n = sum(s['final'] for s in status)
    blockers = readiness(status, nodes, spec.get('required_followups', []))
    for b in status:
        if b['final']:
            if not json.loads((res_dir / f"block-{b['block']}-arms.json").read_text()):
                blockers.append(f"block {b['block']} lacks measured source rows")
            for ext in ('png','pdf'):
                f = fig_dir / f"rolling-{b['block']}.{ext}"
                if not f.exists() or f.stat().st_size <= 1000: blockers.append(f"block {b['block']} lacks figure {ext}")
    (res_dir / 'n93-readiness.json').write_text(json.dumps({'ready': not blockers, 'blockers': blockers}, indent=1))

    # Prediction table: prereg 1-6 (curated) + every node prediction (plan) with scored outcome.
    scored = {}
    for line in (N93 / 'scored_predictions.jsonl').read_text().splitlines():
        try: q = json.loads(line)
        except ValueError: continue
        scored[(q['node'], q['id'])] = q
    from rescore93 import audit, markdown
    plan_preds=json.loads((N93/'plan_predictions.json').read_text())['predictions']
    scored_rows=[json.loads(l) for l in (N93/'scored_predictions.jsonl').read_text().splitlines() if l.strip()]
    node_rows=audit(plan_preds,rows,nodes,campaign,scored_rows,INPUT/'rescore')
    pending_audits=[r for r in node_rows if r['verdict']=='pending' and r['node_status']=='done']
    (res_dir/'n93-scoring-unit-audit.json').write_text(json.dumps(node_rows,indent=1))
    (res_dir/'n93-scoring-spec-proposal.json').write_text(json.dumps({
        'request':'program-owned plan correction; no campaign record edited',
        'rules':node_rows,'pending_completed_nodes':[r['id'] for r in pending_audits]},indent=1))
    if pending_audits: blockers.append('scoring-unit audit incomplete: '+', '.join(r['id'] for r in pending_audits))
    from qualifications94 import blockers as qualification_blockers
    blockers.extend(qualification_blockers(INPUT/'qualifications'))
    (res_dir/'n93-readiness.json').write_text(json.dumps({'ready':not blockers,'blockers':blockers},indent=1))
    table = {'prereg': spec['prereg_rows'], 'node_predictions': node_rows, 'owner_predictions': spec['owner_predictions']}
    (res_dir / 'n93-predictions.json').write_text(json.dumps(table, indent=1, default=str))
    with (out / 'progress.jsonl').open('a') as h: h.write(json.dumps({'fraction': 0.9, 'metrics': {'sections_final': final_n}}) + '\n')

    # Markdown fragment for SUMMARY.md.
    def f(x): return 'n/a' if x is None else (f'{x:.4f}' if isinstance(x, float) else str(x))
    def fmt_pool(p): return (f"strict {p['strict_matches']}/{p['cells']:.0f} = {f(p['strict'])} | resolved-only "
                             f"{p['resolved_matches']}/{p['resolved_cells']:.0f} = {f(p['resolved_only'])} ({p['arms']} arms)")
    md = [f"### Campaign label_agreement (theorem cells only, q0041)\n",
          f"- Frozen-grid theorem cells (blocks 1, 2, 3, 4, 6): {fmt_pool(campaign['frozen_grid_theorem_cells'])}",
          f"- With derived extensions (n04c, n13, n14, n15): {fmt_pool(campaign['with_derived_extensions'])}",
          f"- Dynamics on real preference matrices (n11 Arena, n16b R5, n17 R6): {fmt_pool(campaign['real_P_dynamics'])}",
          f"- All theorem cells: {fmt_pool(campaign['all_theorem_cells'])}",
          f"\n{campaign['definition']} Skipped arms: {len(skipped)}. Per-node table: `n93-campaign-agreement.json`.\n",
          "| block | node | class | arms | strict | resolved-only |", "|---|---|---|---|---|---|"]
    for r in by_node:
        md.append(f"| {r['block']} | {r['node']} | {r['cls']} | {r['arms']} | {r['strict_matches']}/{r['cells']:.0f} = {f(r['strict'])} | "
                  f"{r['resolved_matches']}/{r['resolved_cells']:.0f} = {f(r['resolved_only'])} |")
    md += [f"\n### Block status ({final_n} of 16 final)\n", "| block | status | core nodes | open extensions | ledger arms done/submitted |", "|---|---|---|---|---|"]
    for s in status:
        md.append(f"| {s['block']} | {'final' if s['final'] else ('partial (held open: ' + s['hold'] + ')' if s.get('hold') else 'partial')} | {', '.join(f'{k}: {v}' for k, v in s['core'].items())} | "
                  f"{', '.join(s['open_extensions']) or '-'} | {s['arms_done']}/{s['arms_total']} |")
    md += ["\n### Predictions: preregistered (1-6)\n", "| # | prediction | verdict | evidence | runs |", "|---|---|---|---|---|"]
    for r in spec['prereg_rows']:
        md.append(f"| {r['id']} | {r['text']} | {r['verdict']} | {r['evidence']} | {r['runs']} |")
    md += ["\n### Predictions: plan nodes, including the added R5-R8 (n16-n19)\n", "| node | id | claim | prior p | verdict | measured | runs |", "|---|---|---|---|---|---|---|"]
    for r in node_rows:
        md.append(f"| {r['node']} | {r['id']} | {r['claim']} | {r['p']} | {r['verdict']} | {f(r['measured'])} | {r['runs']} |")
    md += [markdown(node_rows)]
    from realdata93 import report as real_report
    md += [real_report(INPUT/'rescore',rows,res_dir)]
    md += ["\n### Owner amendment predictions\n", "| id | claim | verdict | evidence |", "|---|---|---|---|"]
    for o in spec['owner_predictions']:
        verdict = 'failed' if o['id'] == 'p18-axis' else 'pending'
        evidence = 'r3334: no-winner share .0057 < .02; n18 owner review' if o['id'] == 'p18-axis' else 'Owner-level aggregation not yet supplied; no verdict imputed from a selected arm.'
        md.append(f"| {o['id']} | {o['text']} | {verdict} | {evidence} |")
    md.append(f"\nNode predictions on branches never taken (not run): {sum(r['verdict'].startswith('not run') for r in node_rows)}.")
    (res_dir / 'n93-assembly.md').write_text('\n'.join(md) + '\n')

    (res_dir / 'node_status.json').write_text(json.dumps(nodes, indent=1))
    import shutil
    shutil.copytree(INPUT / 'owner_sections', res_dir / 'owner_sections', dirs_exist_ok=True)
    shutil.copyfile(HERE / 'blocks93.json', res_dir / 'blocks93.json')
    shutil.copytree(INPUT / 'audit', res_dir / 'audit', dirs_exist_ok=True)
    shutil.copytree(INPUT / 'rescore', res_dir / 'rescore_sources', dirs_exist_ok=True)
    shutil.copytree(INPUT / 'qualifications', res_dir / 'qualifications', dirs_exist_ok=True)
    shutil.copyfile(N93/'program_scores.json', res_dir/'program_scores.json')
    mdpath = res_dir / 'n93-assembly.md'
    with mdpath.open('a') as h:
        h.write('\n### Completion blockers\n\n' + '\n'.join('- ' + x for x in blockers) + '\n')
        h.write('\nDerived bookkeeping confidence: about 90% in the provisional pooled strict score to 0.01, inherited from n92; over 99% for the independently reproduced n16b original counts. Missing resolved denominators lower coverage and do not increase evidence for convergence. No seed variability is inferred from deterministic assembly.\n')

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
    for ext in ('png', 'pdf'): fig.savefig(fig_dir / f'n93-campaign-agreement.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)

    # Merge with render.py's result.json.
    prev = json.loads((out / 'result.json').read_text()) if (out / 'result.json').exists() else {'metrics': {}}
    g = campaign['frozen_grid_theorem_cells']; al = campaign['all_theorem_cells']
    metrics = dict(prev.get('metrics', {}))
    metrics.update({'sections_final': final_n, 'sections_present': 16, 'label_agreement': al['strict'],
                    'label_agreement_resolved_only': al['resolved_only'], 'label_agreement_grid_strict': g['strict'],
                    'label_agreement_grid_resolved_only': g['resolved_only'], 'theorem_cells': al['cells'],
                    'theorem_arms': al['arms'], 'skipped_arms': len(skipped), 'ready': not blockers,
                    'figure_pairs': len(list(fig_dir.glob('*.png'))), 'predictions_unit_qualified': sum(r['verdict'] in ('held','failed') for r in node_rows), 'completed_node_predictions_pending_audit': len(pending_audits)})
    result = {'metrics': metrics, 'state': {k: None for k in STATE}, 'cost': 0.0, 'tracking_url': '',
              'snapshot_utc': manifest.get('n93_snapshot_utc'), 'ledger_last_id': manifest.get('ledger_last_id'),
              'state_note': 'Assembly only; no dynamics simulated. Per-arm states are in the block tables.',
              'cpu_wall_seconds': time.monotonic() - t0}
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    with (out / 'progress.jsonl').open('a') as h: h.write(json.dumps({'fraction': 1.0, 'metrics': {'sections_final': final_n}}) + '\n')
    print(json.dumps(result['metrics']))
    if not per_arm: raise SystemExit('no theorem-cell arms found')


if __name__ == '__main__':
    main()
