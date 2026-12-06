"""n97 CPU pass, run after render96.py on a compute host (reads only committed inputs).

Adds to the n93/n96 outputs in $LOOP_RUN_DIR/results:
  1. n16l: past-policy averaging scored by the average m against the regularized Nash target (l1 < 1e-3 and
     E_tau(m) <= 0.01), full denominator of 17,004 trajectories (8,502 cells x 2 starts, 284 shards); missing shards
     and unfinished runs count as failures. The final-read is the verdict; before it lands, a shard pool is shown
     as PARTIAL (a strict lower bound on the full denominator).
  2. n16k: sampling-floor frontier, 'stabilized' (converged to the floor's own fixed point p_lambda) next to
     'recovered' (converged and E_tau(p) <= 0.01 against p_tau*), per floor, without and with 1/t averaging.
  3. n16j: lag-mechanism factorial and published-method comparison (final-read metrics; shard counts until then).
  4. n06c (exact averaged-BR flow convergence) as measured; n06f was cancelled with T5c4 (ruling 00:30), so no new T5c numbers.
  7. Real-data table (rulings 00:30/00:45): one row per test n20-n24 and prior-work extension n25-n29, plus superseded readings.
  5. Program-audited prediction corrections (cell_counts / complete_reader / grouped_proportions sources).
  6. n97 READY gate: n93 blockers, the invalid-arm audit, and every n97 open node until it is terminal.
"""
import collections, datetime, gzip, json, math, os, pathlib, re, sys, time

from closing100 import CLOSING_NODES, node_closed

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
INPUT = HERE / 'inputs'
N93 = INPUT / 'n93'
OPEN_N97 = ['n03', 'n11', 'n17', 'n17b', 'n16i', 'n16k', 'n16l', 'n16j',
            # Rulings 00:30 / 00:45: the real-data robustness tests (n20-n24) and prior-work extensions E1-E6 (n25-n29).
            'n20', 'n21', 'n22', 'n23', 'n24', 'n25', 'n26', 'n27', 'n28', 'n29']
TERMINAL = {'done', 'cancelled'}
DEFERRED_OK = {'n16j'}  # deferred by the planner with no arms; reported as open work, not a READY gate
REAL = [  # (node, test, prior work) for the one real-data table
    ('n20', '(a) tie-aware intransitivity test vs design-preserving BT bootstrap', None),
    ('n21', '(b) held-out log-likelihood gain, BT + cyclic term (incl. GPM row, E3)',
     'E3 Zhang et al. (arXiv 2410.02197): preference embedding (GPM) beats BT on RewardBench and cyclic data'),
    ('n22', '(c) judge cycles: bootstrap CIs, edge robustness, second precision, trace-averaged estimand', None),
    ('n23', '(d) theory label vs simulated outcome on every real cyclic matrix', None),
    ('n24', '(e) parameter-shared neural policy on real judge matrices', None),
    ('n25', 'E1 instruction-level non-transitivity, baseline sensitivity, BT/Borda vs maximal lottery',
     'Xu et al. (ICML 2025, arXiv 2502.14074): instruction-level non-transitivity and baseline-dependent rankings for GPT-4-family judges on AlpacaEval'),
    ('n26', 'E2 Arena cyclic energy vs sampling null; pooled vs within-group',
     'Xing (arXiv 2607.04590): cyclic energy above a sampling null, 57,477 battles, 64 models, p = 0.008 on a 32-model subset'),
    ('n27', 'E4 RewardBench2 cycle incidence and which rule picks the correct answer',
     'arXiv 2510.15514: judge cycle (conflict) rate 4.9% on average, 6.7% max, RewardBench2 non-tie subset'),
    ('n28', 'E5 NLHF algorithms (Nash-MD, Nash-EMA, EGPO, OMWU, COMAL) on real cyclic matrices',
     'Munos et al. 2024; arXiv 2503.08942; 2512.24818; 2410.23223: shown on synthetic or model-based preferences only'),
    ('n29', 'E6 circular-triad consistency ζ per judge', 'Pokharel et al. (AIES 2026, arXiv 2606.30412): ζ for LLM rankers'),
]
SUPPLEMENT = {  # measured side results the setup names for a row (arm, metrics)
    'n27': [('n27-quick-matched-contrast-Qwen3.5-27B', ('cycle_on_minus_off', 'cycle_on_minus_off_low', 'cycle_on_minus_off_high', 'matched_prompts'))],
}
DETAIL = re.compile(r'p_value|pvalue|_ci|ci_|_lo$|_hi$|null|quantile|statistic|observed|gain|zeta|incidence|reproduc|prevalence|agreement|share|configurations|panel', re.I)
N16L_TRAJ, N16L_SHARDS = 17004, 284
N16K_SHARDS_PER_FLOOR = 48
AUDITED = ('cell_counts', 'complete_reader', 'grouped_proportions')
NONPROD = re.compile(r'smoke|preflight|check|control|receipt|audit|(^|-)qual', re.I)


def rid(x):
    return int(x[1:])


def num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def fmt(x, d=3):
    if x is None: return 'n/a'
    if isinstance(x, float): return f'{x:.{d}f}'
    return str(x)


def latest_by_arm(rows, node, pattern):
    """Latest done, unflagged production row per arm name (a resubmitted shard replaces its earlier copy)."""
    out = {}
    for r in rows:
        a = r.get('arm') or ''
        if r['node'] != node or r['status'] != 'done' or r.get('flags') or not re.match(pattern, a) or NONPROD.search(a):
            continue
        if a not in out or rid(r['id']) > rid(out[a]['id']):
            out[a] = r
    return out


def final_read(rows, node):
    aliases = {'n22': {'r24238'}, 'n23': {'r24232'}, 'n25': {'r24235'}}
    rs = [r for r in rows if r['node'] == node and
          (r.get('arm') == 'final-read' or bool(re.fullmatch(re.escape(node) + r'-final-read(-complete)?', r.get('arm') or ''))
           or r['id'] in aliases.get(node, set()))
          and r['status'] == 'done' and not r.get('flags')]
    return max(rs, key=lambda r: rid(r['id'])) if rs else None


def counts(rows, node):
    return dict(collections.Counter(r['status'] for r in rows if r['node'] == node))


# ----------------------------------------------------------------------------- n16l
def n16l(rows):
    shards = latest_by_arm(rows, 'n16l', r'avg-full-s\d+$')
    tot = collections.Counter()
    for r in shards.values():
        m = r['metrics']; n = num(m.get('expected_trajectories'))
        if not n: continue
        tot['expected'] += n
        for k in ('observed_trajectories', 'reached_1e7', 'unfinished', 'wall_capped', 'errors', 'reused_trajectories'):
            tot[k] += num(m.get(k)) or 0
        for k in ('mixture_converged_share', 'current_converged_share', 'mixture_bt_joint_share', 'mixture_bt_stabilized_share'):
            tot[k] += round((num(m.get(k)) or 0) * n)
    fr = final_read(rows, 'n16l')
    out = {'shards_done': len(shards), 'shards_expected': N16L_SHARDS, 'trajectories_expected': N16L_TRAJ,
           'trajectories_in_done_shards': int(tot['expected']), 'arm_counts': counts(rows, 'n16l'),
           'pool': {k: int(v) for k, v in tot.items()},
           'runs': sorted((r['id'] for r in shards.values()), key=rid)}
    for k in ('mixture_converged_share', 'current_converged_share', 'mixture_bt_joint_share', 'mixture_bt_stabilized_share'):
        out[k + '_full_denominator'] = tot[k] / N16L_TRAJ
        out[k + '_done_shards'] = tot[k] / tot['expected'] if tot['expected'] else None
    out['final_read'] = None if not fr else {'run': fr['id'], 'metrics': {k: v for k, v in fr['metrics'].items() if num(v) is not None or isinstance(v, str)}}
    out['final'] = bool(fr) and fr['metrics'].get('missing_shards') == 0
    return out


# ----------------------------------------------------------------------------- n16k
VF = re.compile(r'^(on|avg)_f([0-9.]+)_converged_share$')


def n16k(rows):
    shards = latest_by_arm(rows, 'n16k', r'n16k-r\d+-f[0-9._]+$')
    pool = collections.defaultdict(collections.Counter)
    for r in shards.values():
        m = r['metrics']; pairs = [VF.match(k).groups() for k in m if VF.match(k)]
        n_all = num(m.get('expected_runs')) or num(m.get('runs'))
        if not pairs or not n_all: continue
        n = n_all / len(pairs)  # each shard runs every (variant, floor) pair on the same cells x starts
        for v, f in pairs:
            p = pool[(v, float(f))]
            p['trajectories'] += n; p['shards'] += 1
            p['stabilized'] += round((num(m.get(f'{v}_f{f}_converged_share')) or 0) * n)
            p['recovered'] += round((num(m.get(f'{v}_f{f}_recovery_share')) or 0) * n)
    table = []
    fr = final_read(rows, 'n16k'); fm = fr['metrics'] if fr else {}
    for (v, f), p in sorted(pool.items()):
        key = f'{v}_f{f:g}'
        row = {'variant': v, 'floor': f, 'shards_done': int(p['shards']), 'shards_expected': N16K_SHARDS_PER_FLOOR,
               'trajectories': int(p['trajectories']), 'stabilized': int(p['stabilized']), 'recovered': int(p['recovered']),
               'stabilized_share': p['stabilized'] / p['trajectories'], 'recovered_share': p['recovered'] / p['trajectories'],
               'source': 'shard pool (partial)'}
        if fr and num(fm.get(key + '_converged_share')) is not None:
            row.update(stabilized_share=num(fm.get(key + '_converged_share')), recovered_share=num(fm.get(key + '_recovery_share_p')),
                       recovered_share_m=num(fm.get(key + '_recovery_share_m')),
                       median_Etau_p_stabilized=num(fm.get(key + '_median_Etau_p_converged')), source=f"final-read {fr['id']}")
        table.append(row)
    keys = ('best_recovery_share_Etau_le_0p01', 'best_recovery_variant', 'best_recovery_share_m_Etau_le_0p01', 'best_recovery_m_variant',
            'best_cell_recovery_share', 'best_cell_recovery_variant', 'share_cells_p1_dpo_Etau_le_0p01', 'median_Etau_p1_dpo',
            'T2d_bound_checks', 'T2d_bound_violations', 'label_agreement', 'label_agreement_resolved', 'missing_shards')
    return {'table': table, 'shards_done': len(shards), 'shards_expected': 4 * N16K_SHARDS_PER_FLOOR,
            'arm_counts': counts(rows, 'n16k'), 'final_read': None if not fr else {'run': fr['id'], 'metrics': {k: fm.get(k) for k in keys if k in fm},
            'bands': {k: v for k, v in fm.items() if k.startswith('best_recovery_share_tau') or k.startswith('best_recovery_variant_tau')}},
            'runs': sorted((r['id'] for r in shards.values()), key=rid)}


# ----------------------------------------------------------------------------- n16j, n06c, n06f
def generic_final(rows, node):
    fr = final_read(rows, node)
    fams = collections.Counter(re.sub(r'-\d+$', '', r.get('arm') or '') for r in rows if r['node'] == node)
    return {'arm_counts': counts(rows, node), 'families': dict(fams),
            'final_read': None if not fr else {'run': fr['id'], 'metrics': {k: v for k, v in fr['metrics'].items() if num(v) is not None},
                                               'state': fr.get('state_variables') or {}}}


def n06f(rows):
    shards = latest_by_arm(rows, 'n06f', r'n06f-')
    tot = collections.Counter(); late = []
    for r in shards.values():
        m = r['metrics']
        for k in ('samples_drawn', 'samples_accepted', 'trajectories', 'trajectories_converged', 'unresolved', 'nonconverged', 'errors'):
            tot[k] += num(m.get(k)) or 0
        if num(m.get('max_late_l1')) is not None: late.append(num(m['max_late_l1']))
    out = generic_final(rows, 'n06f')
    out.update(shards_done=len(shards), pool={k: int(v) for k, v in tot.items()}, max_late_l1=max(late) if late else None,
               converged_share_pool=tot['trajectories_converged'] / tot['trajectories'] if tot['trajectories'] else None)
    return out


# ----------------------------------------------------------------------------- audited corrections
def audited(scored):
    last = {}
    for r in scored:
        last[(r['node'], r['id'])] = r
    out = []
    for (node, pid), r in sorted(last.items()):
        s = r.get('score_source') or {}
        if s.get('kind') not in AUDITED or not r.get('correction_job'):
            continue
        prov = r.get('provenance') or {}
        out.append({'node': node, 'id': pid, 'metric': r.get('metric'), 'claim': f"{r.get('metric')} {r.get('op')} {r.get('value')}",
                    'measured': r.get('measured'), 'held': r.get('held'), 'unit': prov.get('unit') or s.get('unit'),
                    'numerator': prov.get('numerator'), 'denominator': prov.get('denominator'), 'evidence_run': s.get('evidence_run'),
                    'kind': s.get('kind'), 'correction_job': r.get('correction_job')})
    return out


def realdata(rows, nodes, plan):
    """One row per real-data node: its frozen predictions read from its final-read (the node's own unit), plus the
    final-read's test statistics, nulls, intervals and p-values. Until the final-read lands the row is PARTIAL."""
    out = []
    for node, test, prior in REAL:
        fr = final_read(rows, node)
        if not fr:  # a node's read run by an agent (e.g. n24's r23763 under agent-j0680): match on the node's prediction metrics
            pm = [q['metric'] for q in plan.values() if q['node'] == node]
            cand = [r for r in rows if r.get('arm') == 'final-read' and r['status'] == 'done' and not r.get('flags') and pm
                    and all(k in (r.get('metrics') or {}) for k in pm)]
            fr = max(cand, key=lambda r: rid(r['id'])) if cand else None
        m = fr['metrics'] if fr else {}
        preds = []
        for key, q in sorted(plan.items()):
            if q['node'] != node: continue
            v = num(m.get(q['metric']))
            held = None if v is None else {'>=': v >= q['value'], '>': v > q['value'], '<=': v <= q['value'], '<': v < q['value']}.get(q['op'])
            preds.append({'id': q['id'], 'claim': f"{q['metric']} {q['op']} {q['value']}", 'measured': v, 'verdict': verdict(held)})
        detail = {k: v for k, v in m.items() if DETAIL.search(k) and (num(v) is not None)}
        for arm, keys in SUPPLEMENT.get(node, []):
            sr = [r for r in rows if r.get('arm') == arm and r['status'] == 'done' and not r.get('flags')]
            if sr:
                x = max(sr, key=lambda r: rid(r['id']))
                detail.update({f"{x['id']}:{k}": x['metrics'][k] for k in keys if num(x['metrics'].get(k)) is not None})
        out.append({'node': node, 'test': test, 'prior_work': prior, 'status': (nodes.get(node) or {}).get('status'),
                    'arm_counts': counts(rows, node), 'final_read': fr['id'] if fr else None, 'predictions': preds, 'detail': detail})
    return {'rows': out}


SUPERSEDED = [
    ('Hodge cyclic share κ minus a binomial (vote-noise) null for Arena, MT-Bench human, R2 groups (n09, n09b, n10, n12)', 'n20 tie-aware design-preserving bootstrap; n26 for Arena pooled vs within-group', 'n20'),
    ('Single-trace thinking-on prevalence without intervals (n16g)', 'n22 bootstrap intervals, edge robustness and the 8-trace averaged estimand', 'n22'),
    ('Last-iterate averaging scores on the unstable real matrices (n16h p16h2 averaging_converges_share 0.195, r12651)', 'n16l: average-policy m scored against both p_τ* and d_BT on all 17,004 trajectories', 'n16l'),
    ('"About 83% of averages recover the regularized Nash target" (rev 67–68, j0460 mixture readout)', 'j0534 correction: that was m → d_BT; n16l reports both targets', 'n16l'),
]


def realdata_md(RD):
    md = ['### Real-data evidence table (rulings 00:30 and 00:45)\n',
          'One row per test or prior-work extension. Verdicts come from each node\'s frozen prediction (written before launch) at the unit '
          'its final-read defines; a row without a final-read is PARTIAL and carries no verdict. Statistic, null quantiles, confidence '
          'intervals and p-values are copied verbatim from the final-read ([table with every value](n97-real-data.json)).\n',
          '| node | test | prior work: their reported result | status | prediction (measured → verdict) | statistics, nulls, CIs |', '|---|---|---|---|---|---|']
    for r in RD['rows']:
        pred = '; '.join(f"{p['id']}: {p['claim']} ({fmt(p['measured'], 4)} → {p['verdict']})" for p in r['predictions']) or '-'
        det = '; '.join(f'{k}={fmt(num(v), 4)}' for k, v in list(r['detail'].items())[:14]) or '-'
        st = f"final-read {r['final_read']}" if r['final_read'] else f"PARTIAL ({r['status'] or 'not started'}; arms {r['arm_counts'] or 'none yet'})"
        md.append(f"| {r['node']} | {r['test']} | {r['prior_work'] or '-'} | {st} | {pred} | {det} |")
    done = {r['node'] for r in RD['rows'] if r['final_read']} | {'n16l'}
    md += ['\n**Superseded real-data readings** (kept in their block sections as history, not dropped):\n',
           '| older reading | superseded by | replacement landed |', '|---|---|---|']
    for old, new, node in SUPERSEDED:
        md.append(f"| {old} | {new} | {'yes' if node in done and node != 'n16l' else ('see n16l above' if node == 'n16l' else 'pending')} |")
    md.append('\n**n24, per configuration (r23771; q0083, q0085).** On-policy IPO and on-policy DPO: label agreement 0.5 each, with 0 of 50 '
              'cyclic prompts agreeing. No neural policy oscillates where the tabular update predicts instability, and no prompt meets the '
              'weak-coupling criterion. Averaging IPO and averaging DPO: agreement 1.0 each. The registered score p24a (maximum over '
              'configurations = 1.0) is reported as that maximum, not as four transfers. Finding: the shared network converges in all four '
              'configurations, with and without averaging (zero oscillation and zero unresolved prompts), so the tabular on-policy instability '
              'does not appear. Averaging is compatible with convergence there, but because the on-policy baseline never oscillated, the data '
              'show no stabilization benefit from averaging in the shared network. (Per-configuration values as read from r23771\'s files by '
              'the planner; the ledger metrics carry only the maximum.)\n')
    md.append('\nThe n23 pooled figure separates fixed-point convergence, local-growth evidence, sustained nonlinear fates and unresolved cells. '
              'Its resolved-only score measures local-stability agreement. Local growth uses the predicted sign and does not independently validate nonlinear fates. '
              'See the n99 four-group counts and figure below. E5 algorithm endpoints are reported separately in n28.\n')
    return md


GATE_RULE = ('Completion gate (q0068): blocks 1–12 and R5–R8 final, plus the ruling items: the real-data table (every row node n20, n21, '
             'n22, n25–n29 terminal) and the pooled dynamics figure (n23 terminal). n24 is a row or "future work": it gates until it is '
             'terminal or the 05:15 PST cutoff (13:15 UTC) passes. N100 additionally requires n27, n17, n03, n11 and n16i to have terminal owner outcomes. A failed/cancelled closing node needs an owner explanation naming the missing part. Extensions (n16l, n17b, n16j) and the scoring-unit audit list are reported, not gating.')
GATE_NODES = ['n20', 'n21', 'n22', 'n23', 'n25', 'n26', 'n27', 'n28', 'n29', 'n17', 'n03', 'n11', 'n16i']
N24_CUTOFF = datetime.datetime(2026, 11, 29, 13, 15, tzinfo=datetime.timezone.utc)
REPORTED = ['n16l', 'n17b', 'n16j']


def gate97(n93_blockers, nodes, now, n24_read=False):
    """q0068 gate: block finality from n93, the real-data row nodes and n23's figure; n24 until terminal or the cutoff."""
    st = lambda n: (nodes.get(n) or {}).get('status')
    node_line = re.compile(r'^n\d+[a-z]*: ')
    blockers = [b for b in n93_blockers if not node_line.match(b) and not b.startswith('scoring-unit audit incomplete')]
    reported = [b for b in n93_blockers if b.startswith('scoring-unit audit incomplete')]
    blockers += [f'{n}: {st(n) or "not started"}' for n in GATE_NODES if not (node_closed(n, nodes.get(n, {})) if n in CLOSING_NODES else st(n) in TERMINAL)]
    if st('n24') not in TERMINAL and not n24_read:  # n24's read may be agent-run (r23763); its row then exists
        (blockers if now < N24_CUTOFF else reported).append(f"n24: {st('n24') or 'not started'}" + ('' if now < N24_CUTOFF else ' (past the 05:15 PST cutoff: future work)'))
    reported += [f'{n}: {st(n) or "not started"}' for n in REPORTED if st(n) not in TERMINAL]
    return blockers, reported


DATASETS = ['arena', 'mtbench', 'rapidata-style', 'rapidata-coherence', 'rapidata-alignment', 'summarize', 'axis', 'multipref', 'prism', 'r6']


def holm(ps):
    """Holm step-down adjusted p-values for a dict name -> p."""
    order = sorted(ps, key=ps.get); m = len(order); out = {}; run = 0.
    for i, k in enumerate(order):
        run = max(run, min(1., (m - i) * ps[k])); out[k] = run
    return out


def dataset_table(rows):
    """Dataset x test: n20's tie-aware intransitivity test (primary design-preserving bootstrap, Holm across datasets, ties-dropped
    variant, per-prompt pooling gain = the preregistered P6b raw-T reading) and n21's held-out gain (fold arms until its final-read)."""
    n20 = {}
    for r in rows:
        a = r.get('arm') or ''; m = r.get('metrics') or {}
        if r['status'] != 'done' or r.get('flags'): continue
        if not ((r['node'] == 'n20' and a.startswith('xtest-')) or a.startswith('n97-posaware-')): continue
        key = (m.get('dataset'), m.get('variant'))
        if key not in n20 or rid(r['id']) > rid(n20[key]['id']): n20[key] = r
    prim = {d: n20[(d, 'primary')] for d in DATASETS if (d, 'primary') in n20}
    adj = holm({d: num(r['metrics'].get('p_value')) for d, r in prim.items() if num(r['metrics'].get('p_value')) is not None})
    n21 = collections.defaultdict(dict)
    for r in rows:
        m = r.get('metrics') or {}
        if r['node'] != 'n21' or r['status'] != 'done' or r.get('flags') or num(m.get('gain_per_vote')) is None: continue
        n21[m.get('dataset')][(m.get('scheme'), m.get('fold'))] = (num(m['gain_per_vote']), r['id'])
    fr21 = final_read(rows, 'n21'); f21 = fr21['metrics'] if fr21 else {}
    out = []
    for d in DATASETS:
        p = prim.get(d); m = p['metrics'] if p else {}
        drop = n20.get((d, 'drop')); folds = n21.get(d, {})
        gains = [g for g, _ in folds.values()]
        out.append({'dataset': d, 'n20_run': p['id'] if p else None, 'T_obs': num(m.get('T_obs')), 'null_q50': num(m.get('null_q50')),
                    'null_q95': num(m.get('null_q95')), 'null_q99': num(m.get('null_q99')), 'boot_q025': num(m.get('boot_q025')),
                    'boot_q975': num(m.get('boot_q975')), 'p_value': num(m.get('p_value')), 'p_holm': adj.get(d),
                    'reject_holm_005': None if adj.get(d) is None else adj[d] <= 0.05, 'votes': m.get('votes'), 'tie_share': num(m.get('tie_share')),
                    'p_ties_dropped': num((drop or {}).get('metrics', {}).get('p_value')), 'ties_dropped_run': (drop or {}).get('id'),
                    'p_position_aware': num(((n20.get((d, 'posaware')) or {}).get('metrics') or {}).get('p_value')),
                    'position_delta': num(((n20.get((d, 'posaware')) or {}).get('metrics') or {}).get('position_delta')),
                    'position_aware_null_q95': num(((n20.get((d, 'posaware')) or {}).get('metrics') or {}).get('null_q95')),
                    'position_aware_run': (n20.get((d, 'posaware')) or {}).get('id'),
                    'per_prompt_pooling_gain_rawT': num(m.get('per_prompt_pooling_gain')),
                    'n21_folds': len(folds), 'n21_mean_gain_per_vote': sum(gains) / len(gains) if gains else None,
                    'n21_runs': sorted((i for _, i in folds.values()), key=rid),
                    'n21_final': {k: v for k, v in f21.items() if d.replace('-', '_') in k.replace('-', '_') and num(v) is not None},
                    'n21_final_read': fr21['id'] if fr21 else None})
    return {'rows': out, 'n20_final_read': (final_read(rows, 'n20') or {}).get('id'), 'datasets_tested': len(prim)}


def dataset_md(DT):
    f = fmt
    md = ['### Real-data table: dataset × test (ruling 00:30, items a and b)\n',
          "MEASURED. (a) n20's frozen tie-aware intransitivity test: statistic T (cyclic part of the fitted log-odds) against a parametric "
          'bootstrap from the fitted BT model that keeps the real design (same pairs, counts per pair, tie rate; prompt- and rater-level '
          'resampling). Holm adjustment across the datasets shown. (b) n21: held-out log-likelihood gain per vote of BT plus a cyclic term '
          'over BT (cross-validated); per-fold values until n21\'s final-read gives the bootstrap CI and verdict. '
          f"n20 final-read: {DT['n20_final_read'] or 'pending (per-dataset arms shown)'}.\n",
          '| dataset | votes | tie share | T observed | null median / 95% / 99% | bootstrap 95% CI of T | p | Holm p | (a) verdict | p, ties dropped | P6b raw-T pooling gain | (b) held-out gain per vote | (b) source |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in DT['rows']:
        if r['n20_run'] is None and not r['n21_folds']: continue
        va = 'n/a' if r['reject_holm_005'] is None else ('rejects BT' if r['reject_holm_005'] else 'does not reject')
        if r['dataset'].startswith('rapidata') and r['reject_holm_005']: va = 'rejects position-blind BT (q0081)'
        fin = '; '.join(f'{k}={f(v, 4)}' for k, v in list(r['n21_final'].items())[:4])
        gb = fin or (f"{f(r['n21_mean_gain_per_vote'], 5)} (mean of {r['n21_folds']} folds, PARTIAL)" if r['n21_folds'] else 'pending')
        md.append(f"| {r['dataset']} | {r['votes'] or 'n/a'} | {f(r['tie_share'])} | {f(r['T_obs'], 4)} | {f(r['null_q50'], 4)} / {f(r['null_q95'], 4)} / "
                  f"{f(r['null_q99'], 4)} | [{f(r['boot_q025'], 4)}, {f(r['boot_q975'], 4)}] | {f(r['p_value'], 4)} | {f(r['p_holm'], 4)} | {va} | "
                  f"{f(r['p_ties_dropped'], 4)} | {f(r['per_prompt_pooling_gain_rawT'], 4)} | {gb} | "
                  f"{r['n21_final_read'] or ', '.join(r['n21_runs'][:3]) + ('…' if len(r['n21_runs']) > 3 else '') or '-'} |")
    sens = [r for r in DT['rows'] if r.get('position_aware_run')]
    md.append('\n**Rapidata identification limit (q0081).** No model pair is observed in both presentation orders for any criterion (r23272), '
              'so within-pair position contrasts are not identified, and the fixed orientation pattern is itself cyclic (orientation-field '
              'cyclic share 0.243–0.245). The primary Rapidata verdict is therefore "rejects position-blind BT", not proof of intrinsic '
              'preference cycles. Sensitivity row: the same statistic against a position-aware BT null (BT plus one global presentation-order '
              'effect δ, fitted through the fixed orientation design and bootstrapped with the same design). Its assumption is a homogeneous '
              'position effect; heterogeneous position effects remain unidentified in this design.\n')
    if sens:
        md += ['| dataset | T observed | position-aware null 95% | p, position-aware null | fitted δ (log-odds to first-presented) | run |', '|---|---|---|---|---|---|']
        for r in sens:
            md.append(f"| {r['dataset']} | {f(r['T_obs'], 4)} | {f(r['position_aware_null_q95'], 4)} | {f(r['p_position_aware'], 4)} | {f(r['position_delta'], 4)} | {r['position_aware_run']} |")
    else:
        md.append('Sensitivity row: pending (n97-posaware-rapidata-* arms).\n')
    md.append('\nP6b (pooling raises the cyclic share), reported both ways as the setup requires: as preregistered, on the raw statistic T, '
              'pooling over prompts lowers the cyclic share where per-prompt matrices exist (negative raw-T pooling gains, e.g. Rapidata '
              'style and alignment), so P6b fails. On summarize and axis the null-excess reading reverses that; that reading is post hoc '
              'and labelled as such. A p-value of 0.0005 is the bootstrap floor (1/2001). [Table with run ids](n97-dataset-by-test.json).\n')
    return md


TB_SOURCES = ['n16b', 'n16c', 'r6', 'arena', 'rapidata']
NLHF = ('egpo', 'nashmd', 'nashema', 'omwu', 'comal', 'fpavg', 'plain')


def target_bias(rows):
    """q0078 target-bias table from the n97-target-bias-<source> arms (latest done unflagged per source), plus each
    method's endpoint target from existing reads: averaging m -> d_BT (n16l), floor -> p_lambda (n16k), NLHF -> n28."""
    tb = {}
    for r in rows:
        a = r.get('arm') or ''
        if not a.startswith('n97-target-bias-') or r['status'] != 'done' or r.get('flags'): continue
        src = a[len('n97-target-bias-'):]
        if src not in tb or rid(r['id']) > rid(tb[src]['id']): tb[src] = r
    out = []
    for src in TB_SOURCES:
        r = tb.get(src); m = (r or {}).get('metrics') or {}
        row = {'source': src, 'run': r['id'] if r else None, 'matrices': m.get('matrices'), 'cyclic_matrices': m.get('cyclic_matrices'),
               'rows': m.get('rows'), 'errors': m.get('errors'), 'control_cf_dbt_max_l1': m.get('control_cf_dbt_max_l1'),
               'control_r23249': m.get('control_r23249_same_tau_cf_median')}
        for t in ('0.05', '0.1', '0.3', 'all'):
            for c in ('same_tau_obs', 'same_tau_cf', 'tau4_obs', 'tau4_cf', 'nonbt_attributed', 'cyclic_only_nonbt_attributed'):
                for k in ('median', 'median_lo', 'median_hi', 'mean', 'mean_lo', 'mean_hi', 'n'):
                    v = m.get(f'{c}_{k}_tau{t}')
                    if v is not None: row[f'{c}_{k}_tau{t}'] = v
        out.append(row)
    n28 = final_read(rows, 'n28'); nm = (n28 or {}).get('metrics') or {}
    ends = [{'method': f'{x} (tuned step, n28)', 'median_l1_to_ptau': num(nm.get(f'{x}_tuned_median_d_ptau')),
             'median_Etau': num(nm.get(f'{x}_tuned_median_Etau')), 'converged_share': num(nm.get(f'{x}_tuned_share')), 'run': (n28 or {}).get('id')}
            for x in NLHF if nm.get(f'{x}_tuned_share') is not None]
    return {'sources': out, 'endpoints': ends}


def target_bias_md(TB):
    f = fmt
    md = ['### Target-bias table (q0078): BT-learning fixed point versus the regularized Nash target\n',
          'MEASURED (n97-target-bias-* arms; τ ∈ {0.05, 0.1, 0.3}, medians over matrix × τ, bootstrap 95% CI of the mean over matrices). '
          '(1) observed ‖d_BT − p_τ*‖₁ at the same τ; (2) the same gap on the exact-BT counterfactual of each matrix (P0 = σ(s_i − s_j), '
          's = row means of logit P; r23249): objective and temperature mismatch alone, with no cycles or reward misfit; (3) the τ/4 '
          'comparison ‖d_BT − p*_{τ/4}‖₁, observed and counterfactual: **diagnostic, not a target**; (4) the signed paired contrast '
          '"effect of replacing this matrix by its BT projection" = (3) observed − (3) on the exact-BT projection, per matrix, negative values kept, '
          'bootstrapped over the same matrices (q0079). It is not "the component attributable to non-BT preferences": ℓ1 distances are not '
          'additive and the projection moves both targets, so it is not a unique decomposition. **A large column (1) alone is never evidence of cycles or of reward misspecification**: '
          'column (2) shows exact-BT matrices have a gap of the same size.\n',
          '| source | matrices (cyclic) | (1) same-τ gap, observed | (2) same-τ gap, exact-BT counterfactual | (3) τ/4 gap observed / counterfactual (diagnostic) | '
          '(4) effect of BT projection: median; mean [95% CI] | (4) on cyclic matrices | controls | run |', '|---|---|---|---|---|---|---|---|---|']
    for r in TB['sources']:
        g = lambda c, k='median': r.get(f'{c}_{k}_tauall')
        if not r['run']:
            md.append(f"| {r['source']} | pending | | | | | | | - |"); continue
        ctl = f"cf solver err {f(r['control_cf_dbt_max_l1'], 9) if isinstance(r['control_cf_dbt_max_l1'], float) else r['control_cf_dbt_max_l1']}"
        if r['control_r23249'] is not None: ctl += f"; r23249 median {f(r['control_r23249'], 5)} (expected 0.68076)"
        md.append(f"| {r['source']} | {r['matrices']} ({r['cyclic_matrices']}) | {f(g('same_tau_obs'), 4)} | {f(g('same_tau_cf'), 4)} | "
                  f"{f(g('tau4_obs'), 5)} / {f(g('tau4_cf'), 5)} | median {f(g('nonbt_attributed'), 5)}; mean {f(g('nonbt_attributed', 'mean'), 5)} [{f(g('nonbt_attributed', 'mean_lo'), 5)}, "
                  f"{f(g('nonbt_attributed', 'mean_hi'), 5)}] | {f(g('cyclic_only_nonbt_attributed', 'mean'), 5)} "
                  f"[{f(g('cyclic_only_nonbt_attributed', 'mean_lo'), 5)}, {f(g('cyclic_only_nonbt_attributed', 'mean_hi'), 5)}] | {ctl} | {r['run']} |")
    md += ['\n**Signed paired contrast (4), effect of replacing each matrix by its BT projection, per τ: median and mean, each with a bootstrap 95% CI over matrices (j0674).**\n',
           '| source | τ | matrices | median [95% CI] | mean [95% CI] | median, cyclic only | mean, cyclic only [95% CI] |', '|---|---|---|---|---|---|---|']
    for r in TB['sources']:
        if not r['run']: continue
        for t in ('0.05', '0.1', '0.3'):
            h = lambda c, k: r.get(f'{c}_{k}_tau{t}')
            if h('nonbt_attributed', 'n') is None: continue
            md.append(f"| {r['source']} | {t} | {h('nonbt_attributed', 'n')} | {f(h('nonbt_attributed', 'median'), 5)} [{f(h('nonbt_attributed', 'median_lo'), 5)}, "
                      f"{f(h('nonbt_attributed', 'median_hi'), 5)}] | {f(h('nonbt_attributed', 'mean'), 5)} [{f(h('nonbt_attributed', 'mean_lo'), 5)}, "
                      f"{f(h('nonbt_attributed', 'mean_hi'), 5)}] | {f(h('cyclic_only_nonbt_attributed', 'median'), 5)} | "
                      f"{f(h('cyclic_only_nonbt_attributed', 'mean'), 5)} [{f(h('cyclic_only_nonbt_attributed', 'mean_lo'), 5)}, {f(h('cyclic_only_nonbt_attributed', 'mean_hi'), 5)}] |")
    md.append('\nReading (derived): column (4) is heavy-tailed. Its median is near 0 while its mean is positive with a CI above 0 on the judge and '
              'aspect matrices, so for most real matrices replacing P by its BT projection leaves the τ/4 gap unchanged, and for a minority it '
              'changes it a lot. This is an effect of the projection, not a decomposition of the gap.\n')
    md += ['\n**Where each method ends, relative to the target** (same matrices; from the existing reads):\n',
           '| method | endpoint | gap to p_τ* |', '|---|---|---|',
           '| explicit BT / DPO-style learning with 1/t averaging (n16l) | d_BT (the average converges to the BT fixed point) | column (1) above |',
           '| sampling floor λ < 1 (n16k) | p_λ, the biased floor fixed point (T2d) | larger than column (1); see the n16k frontier |']
    for e in TB['endpoints']:
        md.append(f"| {e['method']} | p_τ* (converged share {f(e['converged_share'])}) | median ℓ1 {f(e['median_l1_to_ptau'], 9)}, median E_τ {f(e['median_Etau'], 9)} ({e['run']}) |")
    md.append('\nPer-τ values and every run id: [table](n97-target-bias.json).\n')
    return md


def verdict(h):
    return {True: 'held', False: 'failed'}.get(h, 'pending')


def main():
    t0 = time.monotonic()
    out = pathlib.Path(os.environ['LOOP_RUN_DIR']); res_dir = out / 'results'; fig_dir = out / 'figures'
    rows = json.loads(gzip.decompress((INPUT / 'ledger.json.gz').read_bytes()))
    nodes = json.loads((N93 / 'node_status.json').read_text())
    scored = [json.loads(l) for l in (N93 / 'scored_predictions.jsonl').read_text().splitlines() if l.strip()]
    plan = {q['node'] + ':' + q['id']: q for q in json.loads((N93 / 'plan_predictions.json').read_text())['predictions']}
    RD = realdata(rows, nodes, plan)
    L = n16l(rows); K = n16k(rows); J = generic_final(rows, 'n16j'); C = generic_final(rows, 'n06c'); A = audited(scored)
    status = {n: (nodes.get(n) or {}).get('status') for n in OPEN_N97}
    gate = json.loads((res_dir / 'n93-readiness.json').read_text())
    blockers, reported = gate97(gate['blockers'], nodes, datetime.datetime.now(datetime.timezone.utc),
                                n24_read=any(r['node'] == 'n24' and r['final_read'] for r in RD['rows']))
    ready = not blockers
    (res_dir / 'n93-readiness.json').write_text(json.dumps({'ready': ready, 'blockers': blockers, 'n96_blockers': gate['blockers'],
                                                            'n93_blockers': gate.get('n93_blockers'), 'n97_open_nodes': status,
                                                            'reported_not_gating': reported, 'gate_rule': GATE_RULE}, indent=1))
    DT = dataset_table(rows)
    (res_dir / 'n97-dataset-by-test.json').write_text(json.dumps(DT, indent=1))
    n96md = res_dir / 'n96-assembly.md'
    if n96md.exists() and '### READY gate (n96)' in n96md.read_text():  # one READY gate in SUMMARY: n97's replaces n96's
        n96md.write_text(n96md.read_text().split('### READY gate (n96)')[0] + '### READY gate\n\nSee the n97 READY gate below.\n')
    for name, obj in (('n16l-average-policy', L), ('n16k-floor-frontier', K), ('n16j-factorial', J), ('n06c-exact-flow', C),
                      ('real-data', RD), ('audited-corrections', A)):
        (res_dir / f'n97-{name}.json').write_text(json.dumps(obj, indent=1, default=str))

    md = ['## n97 assembly additions\n',
          f"Open nodes tracked by n97: {', '.join(f'{n} ({s})' for n, s in status.items())}.\n",
          '### Past-policy averaging scored by the average policy m (n16l, full denominator)\n']
    if L['final_read']:
        fm = L['final_read']['metrics']
        md.append(f"MEASURED (final-read {L['final_read']['run']}): the average m reaches the regularized Nash target (ℓ1 < 1e-3 and E_τ(m) ≤ 0.01 at "
                  f"t = 1e7) on **{fmt(num(fm.get('mixture_converged_share')))}** of {N16L_TRAJ:,} trajectories; the current policy p on "
                  f"{fmt(num(fm.get('current_converged_share')))}. Average within 1e-3 of its BT fixed point and E_τ ≤ 0.01: "
                  f"{fmt(num(fm.get('mixture_bt_joint_share')))}; within 1e-3 of d_BT regardless of gap: {fmt(num(fm.get('mixture_bt_stabilized_share')))}. Missing shards: {fm.get('missing_shards')}. Prediction p16l1 (≥ 0.8): "
                  f"{'held' if (num(fm.get('mixture_converged_share')) or 0) >= 0.8 else 'not held'}.\n")
    else:
        md.append(f"PARTIAL (no final-read yet): {L['shards_done']} of {N16L_SHARDS} shards done, {L['trajectories_in_done_shards']:,} of "
                  f"{N16L_TRAJ:,} trajectories. Strict share on the full denominator so far (missing shards count as failures, a lower bound): "
                  f"average m reaches the Nash target on {fmt(L['mixture_converged_share_full_denominator'])}; within done shards "
                  f"{fmt(L['mixture_converged_share_done_shards'])} (m) and {fmt(L['current_converged_share_done_shards'])} (current p). "
                  f"Within done shards, m within 1e-3 of d_BT with E_τ(m) ≤ 0.01: {fmt(L['mixture_bt_joint_share_done_shards'])}; within 1e-3 of d_BT: "
                  f"{fmt(L['mixture_bt_stabilized_share_done_shards'])}. No verdict on p16l1 before the final-read.\n")
    md.append('**Two targets, reported separately (correction j0534):** what the average m converges to is the BT flow\'s own fixed point d_BT; '
              'it reaches the regularized Nash target p_τ* only where d_BT is close to p_τ*. "Nash target" rows use ℓ1(m, p_τ*) < 1e-3 and E_τ(m) ≤ 0.01; '
              '"d_BT" rows use ℓ1(m, d_BT) < 1e-3 (and E_τ(m) ≤ 0.01 for the joint row). The rev 67–68 reading "83% recovers the Nash target" compared m with d_BT and is superseded.\n')
    md.append('Unit: trajectories (cell × start), unfinished and error runs are failures. This is finite-speed BT reward learning with 1/t '
              'averaged sampling, not T5(a)\'s exact averaged best-response flow (that is n06c). [Table](n97-n16l-average-policy.json).\n')

    md += ['### Sampling-floor frontier: stabilized versus recovered (n16k)\n',
           "MEASURED. 'Stabilized' = converged to the floor's own fixed point p_λ (biased, T2d); 'recovered' = stabilized and E_τ(p) ≤ 0.01 "
           'against the regularized Nash target p_τ*. Unit: trajectories on j0460\'s every-12th-cell sample of n16h\'s unstable real cells '
           '(731 cells × 2 starts); unresolved runs count as neither. ' +
           (f"Source: final-read {K['final_read']['run']}." if K['final_read'] else
            f"PARTIAL: shard pool, {K['shards_done']} of {K['shards_expected']} shards done; the final-read gives the verdict.") + '\n',
           '| sampling | floor 1−λ | shards | stabilized share | recovered share (p) | recovered share (m) | median E_τ(p), stabilized |',
           '|---|---|---|---|---|---|---|']
    for r in K['table']:
        md.append(f"| {'1/t averaging + floor' if r['variant'] == 'avg' else 'on-policy + floor'} | {r['floor']:g} | {r['shards_done']}/{r['shards_expected']} | "
                  f"{fmt(r['stabilized_share'])} ({r['stabilized']}/{r['trajectories']} pooled) | {fmt(r['recovered_share'])} | "
                  f"{fmt(r.get('recovered_share_m'))} | {fmt(r.get('median_Etau_p_stabilized'), 4)} |")
    if K['final_read']:
        fm = K['final_read']['metrics']
        md.append(f"\nMEASURED: best recovery share {fmt(num(fm.get('best_recovery_share_Etau_le_0p01')))} ({fm.get('best_recovery_variant')}); "
                  f"p16k1 (≥ 0.3): {'held' if (num(fm.get('best_recovery_share_Etau_le_0p01')) or 0) >= 0.3 else 'not held'}. "
                  f"T2(d) bound violations: {fm.get('T2d_bound_violations')} of {fm.get('T2d_bound_checks')} checks.")
    md.append('\nDerived reading: a stronger floor stabilizes more runs but moves the limit to p_λ, so the stabilized and recovered columns separate; '
              'only the recovered column says the remedy reached the regularized Nash target. [Table](n97-n16k-floor-frontier.json).\n')

    md += ['### Lag mechanism factorial and published methods (n16j)\n']
    if J['final_read']:
        fm = J['final_read']['metrics']
        md.append(f"MEASURED (final-read {J['final_read']['run']}), unit: the 2,924 originally stuck n16h runs (strict, unfinished = failure):\n")
        md += ['| quantity | value |', '|---|---|'] + [f'| {k} | {fmt(num(v), 4)} |' for k, v in sorted(fm.items())]
        md.append(f"\np16j1 (stuck share with R < 1 ≥ 0.8): {verdict(None if num(fm.get('stuck_share_with_R_below_1')) is None else num(fm['stuck_share_with_R_below_1']) >= 0.8)}; "
                  f"p16j2 (instant policy converges on ≥ 0.9 of stuck runs): {verdict(None if num(fm.get('instant_policy_converged_share_on_stuck')) is None else num(fm['instant_policy_converged_share_on_stuck']) >= 0.9)}.\n")
    else:
        md.append(f"PARTIAL: no final-read yet. Arms by status: {J['arm_counts'] or 'none submitted'}.\n")
    md.append('Both-exact arm (exact reward and exact averaged best response) is n06c, below. [Table](n97-n16j-factorial.json).\n')

    md += ['### Exact averaged best-response flow (n06c); T5c4 search closed\n']
    if C['final_read']:
        cm = C['final_read']['metrics']
        md.append(f"MEASURED (n06c final-read {C['final_read']['run']}): on T5's exact averaged-BR flow, {int(cm.get('converged', 0)):,} of "
                  f"{int(cm.get('trajectories', 0)):,} trajectories converge; every one of the {int(cm.get('leads', 0))} n16h stuck or oscillating leads "
                  f"converges there ({int(cm.get('leads_converged_on_T5_flow', 0))}), so they are finite-reward-speed effects; certified "
                  f"counterexamples: {int(cm.get('certified', 0))}; stable orbits: {int(cm.get('stable_orbits', 0))}.\n")
    md.append('n06f (T5c4 residual-region search) was cancelled by the authors\' ruling of 00:30: T5c4 is closed, the paper keeps the audited '
              'partial proof results (cycles 1–13) and states the remaining gap as an open problem. No new T5c numbers are reported here.\n')
    md.append('[n06c](n97-n06c-exact-flow.json).\n')

    TB = target_bias(rows)
    (res_dir / 'n97-target-bias.json').write_text(json.dumps(TB, indent=1))
    md += dataset_md(DT)
    md += target_bias_md(TB)
    md += realdata_md(RD)
    md += ['### Program-audited prediction corrections (saved-unit audit)\n',
           'MEASURED by the program\'s audits; these supersede older owner score statements.\n',
           '| node | prediction | claim | measured | verdict | unit | evidence |', '|---|---|---|---|---|---|---|']
    for a in A:
        frac = f" ({a['numerator']}/{a['denominator']})" if a['numerator'] is not None and a['denominator'] else ''
        md.append(f"| {a['node']} | {a['id']} | {a['claim']} | {fmt(num(a['measured']), 4) if num(a['measured']) is not None else a['measured']}{frac} | "
                  f"{verdict(a['held'])} | {a['unit']} | {a['evidence_run']} ({a['correction_job']}) |")
    md.append('\n[Table](n97-audited-corrections.json).\n')
    md += [f"### READY gate (n97, q0068)\n\n{GATE_RULE}\n\n{'READY: the gate is met.' if ready else 'READY is absent. Blockers:'}\n"]
    md += ['- ' + b for b in blockers]
    if reported:
        md += ['\nReported, not gating (q0068):\n'] + ['- ' + b for b in reported]
    (res_dir / 'n97-assembly.md').write_text('\n'.join(md) + '\n')

    if K['table']:
        plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        col = {'on': '#D55E00', 'avg': '#0072B2'}; lab = {'on': 'on-policy + floor', 'avg': '1/t averaging + floor'}
        for v in ('on', 'avg'):
            s = sorted((r for r in K['table'] if r['variant'] == v), key=lambda r: r['floor'])
            if not s: continue
            x = [r['floor'] for r in s]
            ax.plot(x, [r['stabilized_share'] for r in s], '--o', color=col[v], ms=4, label=f'{lab[v]}: stabilized')
            ax.plot(x, [r['recovered_share'] or 0 for r in s], '-s', color=col[v], ms=4, label=f'{lab[v]}: recovered (E$_\\tau$ ≤ 0.01)')
        ax.set_xscale('log'); ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel('Sampling floor 1 − λ'); ax.set_ylabel('Share of trajectories')
        ax.set_title('n16k floor frontier' + (' (partial)' if not K['final_read'] else ''), fontsize=9)
        ax.legend(frameon=False, fontsize=7); ax.grid(color='#DDDDDD', lw=0.5); ax.set_axisbelow(True)
        fig.tight_layout()
        for ext in ('png', 'pdf'): fig.savefig(fig_dir / f'n97-floor-frontier.{ext}', dpi=200, bbox_inches='tight')
        plt.close(fig)

    result = json.loads((out / 'result.json').read_text())
    final_blocks = sum(s['final'] for s in json.loads((res_dir / 'n93-block-status.json').read_text()))
    result['metrics'].update({'sections_final': final_blocks, 'ready': ready, 'n97_blockers': len(blockers),
                              'n16l_shards_done': L['shards_done'], 'n16k_shards_done': K['shards_done'],
                              'audited_corrections': len(A),
                              'realdata_final_reads': sum(bool(r['final_read']) for r in RD['rows'])})
    result['n97_wall_seconds'] = time.monotonic() - t0
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    with (out / 'progress.jsonl').open('a') as h:
        h.write(json.dumps({'fraction': 1.0, 'metrics': {'sections_final': final_blocks, 'ready': ready}}) + '\n')
    print(json.dumps({k: result['metrics'][k] for k in ('sections_final', 'ready', 'n97_blockers', 'n16l_shards_done', 'n16k_shards_done',
                                                         'audited_corrections', 'realdata_final_reads')}))


if __name__ == '__main__':
    main()
