"""n96 CPU pass, run after render.py and render93.py on a compute host (reads only committed inputs).

Adds to the n93 outputs in $LOOP_RUN_DIR/results:
  1. Invalid-arm removal: every n17b recovery arm (arm name 'n17b-recovery*': preflight r12714 and the 651 batches
     r12743-r13393, invalidated by infrastructure audit j0461) is dropped from every block table, and the pass fails if
     any invalid run id remains in a pooled or prediction table.
  2. The Qwen3.5 judge ladder (n16g thinking on / off, n16i engine x precision arms when they land): one row per
     (judge, condition, dataset), item-weighted over unique shards = the prereg judge-level share.
  3. j0460 averaging-plus-floor table, pooled over all done production shards (trajectory unit), and the q0065
     target-versus-stability table (stabilized share next to E_tau for p and m) from the committed per-trajectory rows.
  4. Tracker for the last open nodes (n03, n11, n17, n17b, n06c, n06f, n16i) and their agent-launched arms.
  5. Assembly-local unit candidates for predictions the program still marks pending_audit (input for the program's
     scorer; they never override a program verdict here).
  6. n96 readiness: n93 blockers plus the invalid-arm audit and the n96 open-node list. READY is written by the
     publisher only when this list is empty.
"""
import collections, gzip, json, math, os, pathlib, re, sys, time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
INPUT = HERE / 'inputs'
N93 = INPUT / 'n93'
sys.path.insert(0, str(HERE))
STATE = ['exploitability_E0', 'regularized_gap_Etau', 'max_real_eigenvalue', 'oscillation_amplitude', 'cyclic_share_kappa']
OPEN_N96 = ['n03', 'n11', 'n17', 'n17b', 'n06c', 'n06f', 'n16i']
TRACK_PREFIX = {'n06c': 'n06c', 'n06f': 'n06f', 'n16i': 'n16i', 'n17b': 'n17b-c5', 'n16h': 'j0460'}
NONPROD = re.compile(r'smoke|preflight|check|control|readout|receipt|audit|final-read|(^|-)qual', re.I)
REQUIRED_ITEMS = {'mt': 160, 'alpaca': 200}
INVALID_RANGE = ('r12743', 'r13393')


def is_invalid(r):
    return (r.get('arm') or '').startswith('n17b-recovery')


def rid(x):
    return int(x[1:])


def num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def arg(cmd, flag):
    m = re.search(r'(?:^|\s)' + re.escape(flag) + r'\s+(\S+)', cmd or '')
    return m.group(1) if m else None


def condition(r):
    cmd = r.get('command') or ''
    fam = re.sub(r'-\d{3}$', '', r.get('arm') or '')
    if r['node'] == 'n16i' or fam.startswith('n16i'):
        return 'n16i: ' + fam
    if 'sim/n16g/think' in cmd:
        return 'thinking on (vLLM)'
    dt = arg(cmd, '--dtype') or '?'
    eng = 'CPU' if ' cpu ' in f' {cmd} ' or 'cpufp32' in fam else 'H100'
    return f'thinking off ({eng}, {dt})'


def ladder(rows):
    """Judge-level shares = item-weighted pools of unique shards (latest done unflagged shard per start)."""
    shards = {}
    for r in rows:
        if r['status'] != 'done' or r.get('flags') or r['node'] not in ('n16g', 'n16i'):
            continue
        if NONPROD.search(r.get('arm') or ''):
            continue
        m = r.get('metrics') or {}
        judge = arg(r.get('command'), '--judge'); ds = arg(r.get('command'), '--dataset'); start = arg(r.get('command'), '--start')
        if not judge or not ds or num(m.get('items')) is None:
            continue
        key = (r['node'], judge, condition(r), ds, start)
        if key not in shards or rid(r['id']) > rid(shards[key]['id']):
            shards[key] = r
    groups = collections.defaultdict(list)
    for (node, judge, cond, ds, start), r in shards.items():
        groups[(node, judge, cond, ds)].append(r)
    out = []
    for (node, judge, cond, ds), rs in sorted(groups.items()):
        items = sum(num(r['metrics']['items']) for r in rs)
        def w(k, weight='items'):
            pairs = [(num(r['metrics'].get(k)), num(r['metrics'].get(weight))) for r in rs]
            pairs = [(v, n) for v, n in pairs if v is not None and n]
            tot = sum(n for _, n in pairs)
            return sum(v * n for v, n in pairs) / tot if tot else None
        out.append({'node': node, 'judge': judge, 'condition': cond, 'dataset': ds, 'shards': len(rs),
                    'items': items, 'required_items': REQUIRED_ITEMS.get(ds), 'complete': items >= REQUIRED_ITEMS.get(ds, 1e9),
                    'share_no_condorcet': w('share_no_condorcet'),
                    'share_no_condorcet_single_order': w('share_no_condorcet_single_order'),
                    'share_no_weak_condorcet': w('share_no_weak_condorcet'),
                    'share_borda_outside_support': w('share_borda_outside_support'),
                    'cyclic_share_kappa_mean': w('cyclic_share_kappa'),
                    'cap_hit_share': w('cap_hit_share'),
                    'human_majority_agreement': w('human_majority_agreement', 'human_pairs'),
                    'runs': sorted((r['id'] for r in rs), key=rid)})
    return out


def avgfloor(rows):
    fams = collections.defaultdict(dict)
    for r in rows:
        a = r.get('arm') or ''
        if not a.startswith('j0460-') or r['status'] != 'done' or r.get('flags') or 'smoke' in a:
            continue
        fam = re.sub(r'-r\d+-quick$|-r\d+$', '', a)
        fams[fam][a] = r  # one shard per rank set
    out = []
    for fam, shards in sorted(fams.items()):
        variants = sorted({k[:-2] for r in shards.values() for k in r['metrics'] if k.endswith('_n')})
        for v in variants:
            tot = collections.Counter(); runs = []
            for r in shards.values():
                m = r['metrics']; n = num(m.get(v + '_n')); share = num(m.get(v + '_converged_share'))
                # A shard without a converged share for this variant (j0460-mixture2-*, which reports avg_reached_1e7 and
                # avg_p_l1_lt_1e-3 instead) has no avgfloor count: leave it out rather than crash or count it as 0 (r15411, r15415).
                if not n or share is None:
                    continue
                runs.append(r['id'])
                tot['n'] += n
                tot['converged'] += round(share * n)
                for k in ('oscillating', 'lock_in', 'slow', 'error', 'wall_capped'):
                    tot[k] += num(m.get(f'{v}_{k}')) or 0
            if tot['n']:
                out.append({'family': fam, 'variant': v, 'trajectories': int(tot['n']), 'converged': int(tot['converged']),
                            'converged_share': tot['converged'] / tot['n'],
                            **{k: int(tot[k]) for k in ('oscillating', 'lock_in', 'slow', 'error', 'wall_capped')},
                            'shards': len(runs), 'runs': sorted(runs, key=rid)})
    return out


ETAU_OK = 0.01  # q0065: 'recovered the regularized Nash target' means E_tau <= 0.01 against p_tau*


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs: return None
    k = len(xs) // 2
    return xs[k] if len(xs) % 2 else (xs[k - 1] + xs[k]) / 2


def _share(flags):
    flags = list(flags)
    return sum(flags) / len(flags) if flags else None


def _rows(kind, rows_dir=None):
    d = (rows_dir or INPUT / 'j0460_rows') / kind
    out = {}
    for f in sorted(d.glob('r*.jsonl.gz')):
        out[f.name.split('.')[0]] = [json.loads(l) for l in gzip.decompress(f.read_bytes()).decode().splitlines() if l.strip()]
    return out


def target_vs_stability(rows_dir=None):
    """q0065: each remedy's stabilization rate next to its regularized gap E_tau against p_tau* (lambda = 1 target).

    avgfloor shards (r13405-r13419, every 12th cell): end-of-trajectory current policy p only (avgfloor.py records no m).
    mixture-readout shards (r15396-r15408, every 24th cell): p and the past average m at t = 1e7.
    'stabilized' = converged to the variant's own fixed point (for a floor, the biased p_lambda); 'recovered target' =
    stabilized and E_tau <= 0.01. Every trajectory is in the denominator; unresolved ones count as neither."""
    out = {'etau_threshold': ETAU_OK, 'avgfloor': [], 'mixture': [], 'mixture_paired': []}
    af = _rows('avgfloor', rows_dir)
    by = collections.defaultdict(list)
    for run, rr in af.items():
        for r in rr: by[r['remedy']].append(dict(r, run=run))
    for v, rr in sorted(by.items()):
        conv = [r for r in rr if r.get('converged')]
        out['avgfloor'].append({'variant': v, 'trajectories': len(rr), 'stabilized': len(conv), 'stabilized_share': len(conv) / len(rr),
                                'median_Etau_p_stabilized': _median(r.get('regularized_gap_Etau') for r in conv),
                                'median_Etau_p_all_end': _median(r.get('regularized_gap_Etau') for r in rr),
                                'share_Etau_p_le_thr_all_end': _share((r.get('regularized_gap_Etau') is not None and r['regularized_gap_Etau'] <= ETAU_OK) for r in rr),
                                'recovered_target': sum(r.get('regularized_gap_Etau') is not None and r['regularized_gap_Etau'] <= ETAU_OK for r in conv),
                                'recovered_target_share': sum(r.get('regularized_gap_Etau') is not None and r['regularized_gap_Etau'] <= ETAU_OK for r in conv) / len(rr),
                                'runs': sorted(af, key=rid)})
    mx = _rows('mixture', rows_dir)
    key = lambda r: (r['rank'], r['tau_index'], r['alpha_index'], r['start'])
    byv = collections.defaultdict(dict)
    for run, rr in mx.items():
        for r in rr: byv[r['remedy']][key(r)] = r
    def summ(v, rr, n_all):
        ok = [r for r in rr if r.get('l1m_1e+07') is not None]
        stab = [r for r in ok if r['l1m_1e+07'] < 1e-2]
        return {'variant': v, 'trajectories': n_all, 'reached_1e7': len(ok),
                'm_stabilized_share': _share(r['l1m_1e+07'] < 1e-2 for r in ok),
                'p_stabilized_share': _share(r['l1p_1e+07'] < 1e-2 for r in ok),
                'median_Etau_p': _median(r.get('Etp_1e+07') for r in ok), 'median_Etau_m': _median(r.get('Etm_1e+07') for r in ok),
                'share_Etau_p_le_thr': _share(r['Etp_1e+07'] <= ETAU_OK for r in ok),
                'share_Etau_m_le_thr': _share(r['Etm_1e+07'] <= ETAU_OK for r in ok),
                'm_recovered_target_share': _share(r['l1m_1e+07'] < 1e-2 and r['Etm_1e+07'] <= ETAU_OK for r in ok),
                'runs': sorted(mx, key=rid)}
    for v, d in sorted(byv.items()):
        out['mixture'].append(summ(v, list(d.values()), len(d)))
    if len(byv) > 1:
        common = set.intersection(*({k for k, r in d.items() if r.get('l1m_1e+07') is not None} for d in byv.values()))
        for v, d in sorted(byv.items()):
            out['mixture_paired'].append(summ(v, [d[k] for k in common], len(common)))
    return out


def target_md(tv):
    if not tv['avgfloor'] and not tv['mixture']:
        return ['### Target versus stability (q0065)\n', 'No per-trajectory j0460 rows in this snapshot.\n']
    f = fmt; thr = tv['etau_threshold']
    md = ['### Target versus stability for the averaging and floor remedies (q0065)\n',
          f"MEASURED. 'Stabilized' = the trajectory converged to the variant's own fixed point; for a floor that is the biased p_λ (T2d), "
          f"not the regularized Nash target p_τ*. 'Recovered target' = stabilized and regularized gap E_τ ≤ {thr} against p_τ* (the λ = 1 game). "
          'Denominator: every trajectory (cell × start); unresolved trajectories count as neither. The two columns are separate claims.\n',
          '**End of trajectory, current policy p (j0460 avg-floor shards, every 12th unstable cell; avgfloor.py does not record m).**\n',
          '| variant | stabilized / trajectories | stabilized share | median E_τ(p), stabilized | median E_τ(p), all endpoints | '
          f'E_τ(p) ≤ {thr}, all endpoints | recovered target share |', '|---|---|---|---|---|---|---|']
    for r in tv['avgfloor']:
        md.append(f"| {r['variant']} | {r['stabilized']}/{r['trajectories']} | {f(r['stabilized_share'])} | {f(r['median_Etau_p_stabilized'], 5)} | "
                  f"{f(r['median_Etau_p_all_end'], 5)} | {f(r['share_Etau_p_le_thr_all_end'])} | {f(r['recovered_target_share'])} |")
    for title, rs in (('all trajectories that reached t = 1e7', tv['mixture']),
                      ('paired: trajectories where both variants reached t = 1e7', tv['mixture_paired'])):
        if not rs: continue
        md += [f"\n**t = 1e7, current policy p and past average m (j0460 mixture-readout shards, every 24th unstable cell; {title}).**\n",
               f'| variant | reached 1e7 / trajectories | m → d_BT (ℓ1 < 1e-2) | p → d_BT (ℓ1 < 1e-2) | median E_τ(p) | median E_τ(m) | E_τ(p) ≤ {thr} | E_τ(m) ≤ {thr} | m → d_BT and E_τ(m) ≤ {thr} |',
               '|---|---|---|---|---|---|---|---|---|']
        for r in rs:
            md.append(f"| {r['variant']} | {r['reached_1e7']}/{r['trajectories']} | {f(r['m_stabilized_share'])} | {f(r['p_stabilized_share'])} | "
                      f"{f(r['median_Etau_p'], 5)} | {f(r['median_Etau_m'], 5)} | {f(r['share_Etau_p_le_thr'])} | {f(r['share_Etau_m_le_thr'])} | "
                      f"{f(r['m_recovered_target_share'])} |")
    md.append('\n**Correction (j0534):** in the mixture-readout rows the ℓ1 distances are to the BT flow\'s own fixed point d_BT '
              '(mixture_readout.py\'s x_star), not to the regularized Nash target p_τ*. The earlier statement that about 83% of averages '
              '"recover the regularized Nash target" is superseded: what converges is m → d_BT, and p_τ* is reached only where d_BT is close '
              'to p_τ*. The n16l table below (n97) gives both on the full denominator.')
    md.append('\nDerived reading: the floor\'s rise in the stabilized share is mostly convergence to the biased fixed point p_λ, so it is not a '
              'rise in recovery of the regularized Nash target; compare the stabilized and recovered-target columns row by row. '
              'n16k measures the full convergence-versus-bias frontier across floor strengths and is the reference for that tradeoff. '
              '[Table with run ids](n96-target-vs-stability-j0460.json).\n')
    return md


KEYS = ['label_agreement','label_agreement_strict', 'converged_share', 'certified', 'stable_orbits', 'candidates',
        'converged_share_residual_region', 'residual_region_samples', 'bf16_vs_fp32_prevalence_gap_0p8b',
        'share_no_condorcet', 'trajectories', 'cells']


def tracker(rows, nodes):
    out = []
    for node in OPEN_N96 + ['n16g', 'n16h', 'n09d']:
        pre = TRACK_PREFIX.get(node, node)
        rs = [r for r in rows if not is_invalid(r) and (r['node'] == node or (r.get('arm') or '').startswith(pre + '-'))]
        counts = collections.Counter(r['status'] for r in rs)
        prod = [r for r in rs if r['status'] == 'done' and not r.get('flags') and not NONPROD.search(r.get('arm') or '')]
        latest = max(prod, key=lambda r: rid(r['id'])) if prod else None
        out.append({'node': node, 'status': nodes.get(node, {}).get('status'), 'arm_counts': dict(counts),
                    'done_production_arms': len(prod),
                    'latest_production': None if not latest else {
                        'run': latest['id'], 'arm': latest['arm'],
                        'metrics': {k: latest['metrics'].get(k) for k in KEYS if k in (latest.get('metrics') or {})},
                        'state': {k: (latest.get('state_variables') or {}).get(k) for k in STATE}}})
    return out


def scrub_tables(res_dir, invalid):
    removed = {}
    for f in sorted(res_dir.glob('block-*-arms.json')):
        data = json.loads(f.read_text())
        keep = [x for x in data if x.get('run') not in invalid and not (x.get('arm') or '').startswith('n17b-recovery')]
        if len(keep) != len(data):
            removed[f.name] = sorted({x['run'] for x in data} - {x['run'] for x in keep}, key=rid)
            f.write_text(json.dumps(keep, indent=1))
    hits = {}
    pat = re.compile(r'\b(' + '|'.join(sorted(invalid)) + r')\b') if invalid else None
    # Pooled, prediction, status and block tables sit at the top level; owner prose and archived
    # sources (subdirectories) may cite the invalid range in their correction notices.
    for f in sorted(res_dir.glob('*')):
        if (not f.is_file() or f.suffix not in ('.json', '.csv') or f.name.startswith('n96-')
                or f.name in ('node_status.json', 'blocks93.json', 'program_scores.json', 'result.json')):
            continue
        found = sorted(set(pat.findall(f.read_text(errors='ignore')))) if pat else []
        if found:
            hits[str(f.relative_to(res_dir))] = found[:10]
    return removed, hits


def unit_candidates(rows, nodes, res_dir):
    import program_scores94
    from rescore93 import audit
    plan = json.loads((N93 / 'plan_predictions.json').read_text())['predictions']
    scored = [json.loads(l) for l in (N93 / 'scored_predictions.jsonl').read_text().splitlines() if l.strip()]
    campaign = json.loads((res_dir / 'n93-campaign-agreement.json').read_text())
    last = {}
    for r in scored:
        last[(r['node'], r['id'])] = r
    pending = {k for k, r in last.items() if (r.get('score_source') or {}).get('kind') == 'pending_audit'}
    saved = program_scores94.corrected
    program_scores94.corrected = lambda *a, **k: None
    try:
        local = audit(plan, rows, nodes, campaign, scored, INPUT / 'rescore')
    finally:
        program_scores94.corrected = saved
    out = []
    for r in local:
        if (r['node'], r['id']) not in pending:
            continue
        out.append({k: r[k] for k in ('node', 'id', 'claim', 'measured', 'verdict', 'unit', 'method', 'evidence_runs', 'node_status', 'pending_reason')})
    return out


def fmt(x, d=3):
    if x is None: return 'n/a'
    if isinstance(x, float): return f'{x:.{d}f}'
    return str(x)


def main():
    t0 = time.monotonic()
    out = pathlib.Path(os.environ['LOOP_RUN_DIR']); res_dir = out / 'results'; fig_dir = out / 'figures'
    rows = json.loads(gzip.decompress((INPUT / 'ledger.json.gz').read_bytes()))
    nodes = json.loads((N93 / 'node_status.json').read_text())
    invalid = {r['id'] for r in rows if is_invalid(r)}
    batch = sorted((i for i in invalid if rid(INVALID_RANGE[0]) <= rid(i) <= rid(INVALID_RANGE[1])), key=rid)
    removed, hits = scrub_tables(res_dir, invalid)
    lad = ladder(rows); avf = avgfloor(rows); trk = tracker(rows, nodes); tvs = target_vs_stability()
    cands = unit_candidates(rows, nodes, res_dir)
    gate = json.loads((res_dir / 'n93-readiness.json').read_text())
    blockers = list(gate['blockers'])
    if hits:
        blockers.append('invalid n17b recovery run ids remain in: ' + ', '.join(hits))
    if not lad:
        blockers.append('no Qwen3.5 ladder rows found in the ledger snapshot')
    for t in trk:
        if t['node'] in OPEN_N96 and t['status'] != 'done' and f"{t['node']}: {t['status']}" not in blockers:
            blockers.append(f"{t['node']}: {t['status'] or 'missing'}")
    ready = not blockers
    audit = {'invalid_rule': "arm name starts with 'n17b-recovery' (infrastructure audit j0461; corrupt tau in the recovery manifest)",
             'invalid_runs': len(invalid), 'batch_runs_in_r12743_r13393': len(batch),
             'other_invalid_runs': sorted(invalid - set(batch), key=rid),
             'removed_from_block_tables': removed, 'remaining_hits_outside_owner_text': hits}
    (res_dir / 'n96-invalid-arms.json').write_text(json.dumps(audit, indent=1))
    (res_dir / 'n96-qwen35-ladder.json').write_text(json.dumps(lad, indent=1))
    (res_dir / 'n96-avgfloor-j0460.json').write_text(json.dumps(avf, indent=1))
    (res_dir / 'n96-target-vs-stability-j0460.json').write_text(json.dumps(tvs, indent=1))
    (res_dir / 'n96-open-nodes.json').write_text(json.dumps(trk, indent=1, default=str))
    (res_dir / 'n96-unit-candidates.json').write_text(json.dumps(cands, indent=1, default=str))
    (res_dir / 'n93-readiness.json').write_text(json.dumps({'ready': ready, 'blockers': blockers, 'n93_blockers': gate['blockers']}, indent=1))

    md = ['## n96 assembly additions\n',
          '### Invalid n17b recovery arms removed\n',
          f"MEASURED bookkeeping: {len(invalid)} arms match the invalid rule ({len(batch)} batch arms r12743–r13393 plus "
          f"{', '.join(audit['other_invalid_runs']) or 'none'}, the recovery preflight whose manifest carried the corrupted temperature). "
          f"Rows removed from block tables in this pass: {sum(len(v) for v in removed.values())}. Remaining invalid run ids in pooled, "
          f"prediction or block tables: {len(hits)} files. No agreement pool, verdict or figure uses them; the original grid r9280–r12295 "
          "and reader r12713 are unaffected. The retracted j0446 per-arm numbers are removed from the owner text. "
          "[Audit](n96-invalid-arms.json).\n",
          '### Qwen3.5 judge ladder (R5, MT-Bench and AlpacaEval)\n',
          'MEASURED: one row per judge × condition × dataset, item-weighted over unique shards (latest done shard per start), which equals the '
          'prereg judge-level share over all question-turns when coverage is complete. P_ij is the logit average over both orders. Thinking on '
          'uses a 4096-token cap (cap-hit share shown; capped pairs are kept). n16i rows (engine × precision on the small judges) appear here as they land.\n',
          '| node | judge | condition | data | items | no Condorcet winner | single order | no weak winner | Borda outside ML support | mean κ | cap hit | human agree |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in lad:
        md.append(f"| {r['node']} | {r['judge'].split('/')[-1]} | {r['condition']} | {r['dataset']} | {fmt(r['items'],0)}/{r['required_items']} | "
                  f"{fmt(r['share_no_condorcet'])} | {fmt(r['share_no_condorcet_single_order'])} | {fmt(r['share_no_weak_condorcet'])} | "
                  f"{fmt(r['share_borda_outside_support'])} | {fmt(r['cyclic_share_kappa_mean'])} | {fmt(r['cap_hit_share'])} | {fmt(r['human_majority_agreement'])} |")
    md.append('\nIncomplete rows (items below the required count) are partial and not judge-level verdicts. '
              'The n16g owner outcome in the R5 section carries the interpretation; [table](n96-qwen35-ladder.json).\n')
    md += ['### Past-policy averaging plus a sampling floor on the unstable real judge matrices (j0460)\n',
           'MEASURED: n16h\'s unstable AlpacaEval judge cells (same starts, 1e7 horizon and fate rules as n16h\'s 1/t averaging). '
           'Variants: avg = plain 1/t averaging; avgfl0.9 / avgfl0.5 = averaging with a constant floor, sampling mu = (1-λ)/n + λ m with λ = 0.9 / 0.5; '
           'avgglie = decaying floor ε_t = min(0.5, 1/sqrt(1+t)). Unit: trajectories (cell × start), pooled over every done shard; '
           'unconverged trajectories count as misses.\n',
           '| family | variant | converged / trajectories | share | oscillating | lock-in | slow | wall-capped | errors | shards |',
           '|---|---|---|---|---|---|---|---|---|---|']
    for r in avf:
        md.append(f"| {r['family']} | {r['variant']} | {r['converged']}/{r['trajectories']} | {fmt(r['converged_share'])} | {r['oscillating']} | "
                  f"{r['lock_in']} | {r['slow']} | {r['wall_capped']} | {r['error']} | {r['shards']} |")
    for fam in sorted({r['family'] for r in avf}):
        rs = {r['variant']: r for r in avf if r['family'] == fam}
        if 'avg' in rs:
            base = rs['avg']['converged_share']
            md.append(f"\nDerived ({fam}): plain averaging converges on {fmt(base)} of trajectories; " + '; '.join(
                f"{v} {fmt(r['converged_share'])} ({'+' if r['converged_share'] >= base else ''}{fmt(r['converged_share'] - base)})"
                for v, r in sorted(rs.items()) if v != 'avg') + '. The effect of a floor depends on its strength, so no single '
                'statement about "the floor" covers all variants.')
    md.append('\n[Table with run ids](n96-avgfloor-j0460.json). Wall-capped trajectories stopped at the per-cell time cap before the horizon; '
              'they are unresolved, not evidence of non-convergence. These shares are stabilization rates; the regularized gap of '
              'each is in the next table.\n')
    md += target_md(tvs)
    md += ['### Last open nodes\n', '| node | status | arms by status | done production arms | latest production arm | key metrics |', '|---|---|---|---|---|---|']
    for t in trk:
        lp = t['latest_production']
        md.append(f"| {t['node']} | {t['status']} | {', '.join(f'{k}: {v}' for k, v in sorted(t['arm_counts'].items())) or '-'} | "
                  f"{t['done_production_arms']} | {lp['run'] + ' ' + lp['arm'] if lp else '-'} | "
                  f"{'; '.join(f'{k}={fmt(num(v) if num(v) is not None else v)}' for k, v in (lp['metrics'] if lp else {}).items()) or '-'} |")
    md.append('\n[Tracker with state variables](n96-open-nodes.json). Agent-launched arms are matched by their name prefix '
              '(n06c-, n06f-, n16i-, n17b-c5-, j0460-). n09d is a deferred block-9 extension (its qualification arm r6019 failed); '
              'it is reported, not a READY gate.\n')
    md += ['### Predictions still pending the program\'s unit audit\n',
           f"{len(cands)} predictions carry the program's pending_audit source. For each, the assembly's own unit reduction is listed in "
           "[n96-unit-candidates.json](n96-unit-candidates.json) as input to the program scorer; it never replaces a program verdict here. "
           f"Of these, {sum(c['verdict'] in ('held','failed') for c in cands)} have a qualified assembly-local value.\n",
           f"### READY gate (n96)\n\n{'READY: every block 1–12 and R5–R8 is final and every open node is terminal.' if ready else 'READY is absent. Blockers:'}\n"]
    md += ['- ' + b for b in blockers]
    (res_dir / 'n96-assembly.md').write_text('\n'.join(md) + '\n')

    if avf:
        plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
        lab = [f"{r['variant']}" + (f" ({r['family'].replace('j0460-', '')})" if len({x['family'] for x in avf}) > 1 else '') for r in avf]
        fig, ax = plt.subplots(figsize=(5.0, 0.35 * len(avf) + 1.0))
        ax.barh(range(len(avf)), [r['converged_share'] for r in avf], color='#0072B2')
        for i, r in enumerate(avf):
            ax.text(r['converged_share'] + 0.01, i, f"{r['converged']}/{r['trajectories']}", va='center', fontsize=8)
        ax.set_yticks(range(len(avf)), lab); ax.invert_yaxis(); ax.set_xlim(0, 1.1)
        ax.set_xlabel('Share of trajectories converged (unresolved = not converged)')
        ax.set_title('Averaging + sampling floor on unstable judge matrices (j0460)', fontsize=9)
        ax.grid(axis='x', color='#DDDDDD', lw=0.5); ax.set_axisbelow(True)
        fig.tight_layout()
        for ext in ('png', 'pdf'): fig.savefig(fig_dir / f'n96-avgfloor-j0460.{ext}', dpi=200, bbox_inches='tight')
        plt.close(fig)

    result = json.loads((out / 'result.json').read_text())
    final_blocks = sum(s['final'] for s in json.loads((res_dir / 'n93-block-status.json').read_text()))
    result['metrics'].update({'sections_final': final_blocks, 'ready': ready, 'n96_blockers': len(blockers),
                              'invalid_rows_removed': sum(len(v) for v in removed.values()), 'invalid_hits': len(hits),
                              'ladder_rows': len(lad), 'avgfloor_rows': len(avf), 'unit_candidates': len(cands),
                              'target_rows': len(tvs['avgfloor']) + len(tvs['mixture'])})
    result['n96_wall_seconds'] = time.monotonic() - t0
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    with (out / 'progress.jsonl').open('a') as h:
        h.write(json.dumps({'fraction': 1.0, 'metrics': {'sections_final': final_blocks, 'ready': ready}}) + '\n')
    print(json.dumps({k: result['metrics'][k] for k in ('sections_final', 'ready', 'n96_blockers', 'invalid_rows_removed', 'invalid_hits', 'ladder_rows', 'avgfloor_rows', 'unit_candidates')}))
    # Failures here become READY blockers, never a failed pass: a failed pass stops the durable watcher.


if __name__ == '__main__':
    main()
