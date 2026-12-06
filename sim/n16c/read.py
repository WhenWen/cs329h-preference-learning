"""n16c static read: single-order and judge-pooled preference matrices from the frozen R5 snapshot.

Units (preregistered style): prompts (question-turns / instructions) within one view. Equal-weight views get
n16's full matrix_stats (exact maximal lottery, Borda outside support, E0, E_tau). Dirichlet-weighted pools use
the cheap winner/cycle statistics over `--draws` weight draws per prompt (seed 0, per-prompt substreams).
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from sim.n16.analysis import matrix_stats
from sim.n16c import core

OUT = None
HUMAN = json.loads((core.DATA / 'human_votes.json').read_text())['items']
FULL_KEYS = ('no_condorcet', 'no_weak_condorcet', 'borda_outside_support', 'any_borda_winner_outside_support',
             'cyclic_share_kappa', 'intransitive_triads', 'exploitability_E0', 'regularized_gap_Etau', 'l1_borda_maximal_lottery')


def human(P, iid):
    votes = HUMAN.get(iid, {}).get('human_votes', [])
    agree = []
    for v in votes:
        p = P[v['i'], v['j']]; label = .5 if abs(p - .5) <= 1e-8 else float(p > .5)
        agree.append(float(label == v['majority']))
    return agree


def float_stats(P):
    """Float-LP version of the matrix_stats fields used here (maximal-lottery support by per-item LP, as n16b)."""
    from scipy.optimize import linprog
    from scipy.special import logsumexp
    P = np.asarray(P, float); n = len(P); A = P - .5
    kw = dict(A_ub=A, b_ub=np.zeros(n), A_eq=np.ones((1, n)), b_eq=[1.], bounds=(0., None), method='highs')
    lp = linprog(np.zeros(n), **kw)
    if not lp.success: raise RuntimeError('float LP failed: ' + str(lp.message))
    support = []
    for i in range(n):
        c = np.zeros(n); c[i] = -1; r = linprog(c, **kw)
        if r.success and r.x[i] > 1e-7: support.append(i)
    ml = lp.x
    borda = P.mean(1); winners = np.flatnonzero(borda >= borda.max() - 1e-8); bp = np.zeros(n); bp[winners] = 1 / len(winners)
    tau = .1; pos = bp > 0
    gap = tau * (logsumexp(A @ bp / tau) - np.log(n)) + tau * np.sum(bp[pos] * np.log(n * bp[pos]))
    f = core.fast(P)
    return dict(no_condorcet=f['no_condorcet'], no_weak_condorcet=f['no_weak_condorcet'],
                borda_outside_support=int(all(int(i) not in support for i in winners)),
                any_borda_winner_outside_support=int(any(int(i) not in support for i in winners)),
                cyclic_share_kappa=f['cyclic_share_kappa'], intransitive_triads=f['triads'],
                exploitability_E0=float(max(A @ bp)), regularized_gap_Etau=float(gap), l1_borda_maximal_lottery=float(np.sum(abs(bp - ml))),
                maximal_support_union=support, borda_winners=winners.tolist())


def describe(P, L, iid, full=True):
    row = core.fast(P, L)
    if full:
        try:
            s = matrix_stats(P, L); row['lottery_fallback'] = 0
        except Exception as e:   # exact-rational solver assertion (r9020): float LP, flagged and counted
            s = float_stats(P); row['lottery_fallback'] = 1; row['lottery_error'] = repr(e)[:200]
        row.update({('full_' + k): s[k] for k in FULL_KEYS})
        row['maximal_support'] = s['maximal_support_union']; row['borda_winners'] = s['borda_winners']
    row['human'] = human(P, iid)
    return row


DKEYS = ('no_condorcet', 'no_weak_condorcet', 'no_condorcet_robust', 'no_weak_condorcet_robust', 'cycle', 'cycle_robust', 'cyclic_share_kappa')


def pair_fields(a, b):
    """a: probability-space pool, b: logit-space pool, same members, weights and order view."""
    out = {}
    for k in ('cycle_robust', 'no_weak_condorcet_robust', 'cycle', 'no_condorcet'):
        out[f'prob_{k}'] = a[k]; out[f'logit_{k}'] = b[k]
        out[f'created_{k}'] = int(a[k] and not b[k]); out[f'removed_{k}'] = int(b[k] and not a[k])
    return out


def drow(ds, iid, g, rule, fp32, mem, all_ok, draws, acc, human_acc):
    return dict(scope='pooled', dataset=ds, id=iid, group=g, family=g, rule=rule, weighting='dirichlet', fp32=fp32,
                n_members=len(mem), members_transitive=all_ok, draws=draws, **dict(acc),
                any_draw_no_weak_condorcet_robust=int(acc['no_weak_condorcet_robust'] > 0),
                human_rate=float(np.mean(human_acc)) if human_acc else None, human=[])


def task(key, judges, draws, full):
    ds, iid = key; rows = []; t0 = time.time()
    # Within-judge views.
    within_ok = {}
    for j, r in sorted(judges.items()):
        views = core.judge_views(r)
        within_ok[j] = core.transitive_with_winner(views['logit_average'][0])
        for view, (P, L) in views.items():
            rows.append(dict(scope='within', dataset=ds, id=iid, group=j, family=core.family(j), rule=view, weighting='single',
                             fp32=r['fp32'], n_members=1, members_transitive=int(within_ok[j]), **describe(P, L, iid, full)))
    # Judge pools.
    rng_base = int(hashlib.sha256(f'{ds}|{iid}'.encode()).hexdigest()[:8], 16)
    for g in core.GROUPS:
        mem = core.group_members(judges, g)
        if len(mem) < 2 or (g == 'family_balanced' and len({core.family(j) for j in mem}) < 2): continue
        recs = [judges[j] for j in mem]; w = core.group_weights(mem, g)
        all_ok = int(all(within_ok[j] for j in mem)); fp32 = all(judges[j]['fp32'] for j in mem)
        eq = {}
        for ri, rule in enumerate(core.RULES):
            P, L = core.pool(recs, rule, w)
            row = dict(scope='pooled', dataset=ds, id=iid, group=g, family=g, rule=rule, weighting='equal', fp32=fp32,
                       n_members=len(mem), members_transitive=all_ok, space=('logit' if rule.startswith('logit') else 'probability' if rule.startswith('prob') else 'vote'),
                       **describe(P, L, iid, full))
            if rule.startswith('logit'): row.update(core.curl_decomposition(recs, mem, rule, w, L))
            rows.append(row); eq[rule] = row
        for pr, lr in core.PAIRS:   # probability-space cycles that vanish in logit space are pooling-created
            a, b = eq[pr], eq[lr]
            rows.append(dict(scope='pair', dataset=ds, id=iid, group=g, rule=f'{pr}|{lr}', weighting='equal', fp32=fp32, n_members=len(mem),
                             members_transitive=all_ok, **pair_fields(a, b)))
        if draws and g != 'family_balanced':
            gi = core.GROUPS.index(g)
            for ri, rule in enumerate(core.RULES):
                if not rule.startswith('vote'): continue
                rng = np.random.default_rng([0, rng_base, gi, ri]); acc = defaultdict(float); human_acc = []
                for _ in range(draws):
                    Pd, Ld = core.pool(recs, rule, rng.dirichlet(np.ones(len(mem)))); f = core.fast(Pd, Ld)
                    for k in DKEYS: acc[k] += f[k] / draws
                    human_acc += human(Pd, iid)
                rows.append(drow(ds, iid, g, rule, fp32, mem, all_ok, draws, acc, human_acc))
            for pi, (pr, lr) in enumerate(core.PAIRS):   # the same weight draw in both spaces
                rng = np.random.default_rng([0, rng_base, gi, 100 + pi]); acc = {pr: defaultdict(float), lr: defaultdict(float)}
                hum = {pr: [], lr: []}; pacc = defaultdict(float)
                for _ in range(draws):
                    wd = rng.dirichlet(np.ones(len(mem))); fs = {}
                    for rule in (pr, lr):
                        Pd, Ld = core.pool(recs, rule, wd); fs[rule] = core.fast(Pd, Ld)
                        for k in DKEYS: acc[rule][k] += fs[rule][k] / draws
                        hum[rule] += human(Pd, iid)
                    for k, v in pair_fields(fs[pr], fs[lr]).items(): pacc[k] += v / draws
                for rule in (pr, lr): rows.append(drow(ds, iid, g, rule, fp32, mem, all_ok, draws, acc[rule], hum[rule]))
                rows.append(dict(scope='pair', dataset=ds, id=iid, group=g, rule=f'{pr}|{lr}', weighting='dirichlet', fp32=fp32, n_members=len(mem),
                                 members_transitive=all_ok, draws=draws, **pacc))
    return rows, time.time() - t0


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        if r['scope'] != 'pair': groups[(r['dataset'], r['scope'], r['group'], r['rule'], r['weighting'])].append(r)
    table = []
    for (ds, scope, g, rule, wt), rr in sorted(groups.items()):
        n = len(rr); m = lambda k: float(np.mean([r[k] for r in rr if r.get(k) is not None])) if any(r.get(k) is not None for r in rr) else None
        hum = [y for r in rr for y in r.get('human', [])]
        cond = [r for r in rr if r['members_transitive']]
        row = dict(dataset=ds, scope=scope, group=g, rule=rule, weighting=wt, n_prompts=n,
                   fp32_share=float(np.mean([r['fp32'] for r in rr])), mean_members=m('n_members'),
                   share_no_condorcet=m('no_condorcet'), share_no_weak_condorcet=m('no_weak_condorcet'),
                   share_no_condorcet_robust=m('no_condorcet_robust'), share_no_weak_condorcet_robust=m('no_weak_condorcet_robust'),
                   share_cycle=m('cycle'), share_cycle_robust=m('cycle_robust'),
                   median_kappa=float(np.median([r['cyclic_share_kappa'] for r in rr])), mean_ties_share=m('ties_share'),
                   share_borda_outside_support=m('full_borda_outside_support'),
                   median_E0=float(np.median([r['full_exploitability_E0'] for r in rr])) if rr[0].get('full_exploitability_E0') is not None else None,
                   median_Etau=float(np.median([r['full_regularized_gap_Etau'] for r in rr])) if rr[0].get('full_regularized_gap_Etau') is not None else None,
                   label_agreement=float(np.mean(hum)) if hum else m('human_rate'), human_pairs=len(hum),
                   n_members_transitive=len(cond),
                   created_no_weak_condorcet_robust=(float(np.mean([r['no_weak_condorcet_robust'] for r in cond])) if cond else None),
                   created_no_condorcet_robust=(float(np.mean([r['no_condorcet_robust'] for r in cond])) if cond else None),
                   created_cycle_robust=(float(np.mean([r['cycle_robust'] for r in cond])) if cond else None),
                   any_draw_no_weak_condorcet_robust=m('any_draw_no_weak_condorcet_robust'),
                   lottery_fallback=sum(r.get('lottery_fallback', 0) for r in rr),
                   max_decomposition_error=max((r['decomposition_error'] for r in rr if 'decomposition_error' in r), default=None),
                   mean_curl_retention=m('curl_retention'), share_kappa_above_all_members=m('kappa_above_all_members'),
                   median_kappa_members_max=(float(np.median([r['kappa_members_max'] for r in rr])) if 'kappa_members_max' in rr[0] else None))
        if wt != 'dirichlet':
            for tol in ('', '_robust'):
                for wnr in ('strict', 'weak', 'none'):
                    for cyc in (0, 1):
                        row[f'joint{tol}_{wnr}_cycle{cyc}'] = sum(r['winner' + tol] == wnr and r['cycle' + tol] == cyc for r in rr)
        table.append(row)
    return table


def summarize_pairs(rows):
    groups = defaultdict(list)
    for r in rows:
        if r['scope'] == 'pair': groups[(r['dataset'], r['group'], r['rule'], r['weighting'])].append(r)
    table = []
    for (ds, g, rule, wt), rr in sorted(groups.items()):
        row = dict(dataset=ds, group=g, rule=rule, weighting=wt, n_prompts=len(rr), fp32_share=float(np.mean([r['fp32'] for r in rr])))
        for k in sorted(k for k in rr[0] if k.startswith(('prob_', 'logit_', 'created_', 'removed_'))):
            row['share_' + k] = float(np.mean([r[k] for r in rr]))
        cond = [r for r in rr if r['members_transitive']]
        row['n_members_transitive'] = len(cond)
        row['created_cycle_robust_given_members_transitive'] = float(np.mean([r['created_cycle_robust'] for r in cond])) if cond else None
        table.append(row)
    return table


def curl_attribution(rows):
    acc = defaultdict(list)
    for r in rows:
        if r['scope'] == 'pooled' and r['weighting'] == 'equal' and r.get('curl_contribution'):
            for j, c in r['curl_contribution'].items():
                if c is not None: acc[(r['dataset'], r['group'], r['rule'], j)].append(c)
    return [dict(dataset=d, group=g, rule=ru, judge=j, prompts=len(v), mean_contribution=float(np.mean(v)), median_contribution=float(np.median(v)))
            for (d, g, ru, j), v in sorted(acc.items())]


def write_csv(path, table):
    cols = list(dict.fromkeys(k for t in table for k in t))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); [w.writerow(t) for t in table]


def bt_control(trials=2000):
    """Exactly-BT judges: logit-space pools have zero curl (derived); probability-space pools can still cycle (j0411 r12376)."""
    rng = np.random.default_rng(0); max_logit_kappa = 0.; prob_cycles = 0
    for _ in range(trials):
        n = 6; k = rng.integers(2, 5); w = rng.dirichlet(np.ones(k))
        recs = []
        for _ in range(k):
            sc = rng.normal(0, 3, n); F = sc[:, None] - sc[None, :]; recs.append(dict(F=F, R=F))
        Pl, Ll = core.pool(recs, 'logit', w); Pp, _ = core.pool(recs, 'prob', w)
        max_logit_kappa = max(max_logit_kappa, core.fast(Pl, Ll)['cyclic_share_kappa'])
        prob_cycles += core.fast(Pp)['cycle']
    return dict(control_bt_logit_max_kappa=max_logit_kappa, control_bt_prob_cycle_share=prob_cycles / trials, control_trials=trials)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--draws', type=int, default=200); ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--no-full', action='store_true')
    args = ap.parse_args()
    out = Path(os.environ.get('LOOP_RUN_DIR', 'n16c-out')); out.mkdir(parents=True, exist_ok=True)
    start = time.time(); prog = (out / 'progress.jsonl').open('a')
    control = bt_control()
    if control['control_bt_logit_max_kappa'] > 1e-20: raise SystemExit(f'BT logit-pool control failed: {control}')
    items, sha = core.load(); keys = sorted(items)[:args.limit] if args.limit else sorted(items)
    prog.write(json.dumps(dict(fraction=0., metrics=dict(prompts=len(keys), snapshot_sha256=sha))) + '\n'); prog.flush()
    rows = []; slow = 0.
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(task, k, items[k], args.draws, not args.no_full) for k in keys]
        for i, fu in enumerate(as_completed(futs)):
            got, sec = fu.result(); rows += got; slow = max(slow, sec)
            if (i + 1) % 25 == 0 or i + 1 == len(futs):
                prog.write(json.dumps(dict(fraction=(i + 1) / len(futs), metrics=dict(prompts_done=i + 1, slowest_prompt_s=slow))) + '\n'); prog.flush()
    if len(rows) == 0: raise SystemExit('no rows')
    with gzip.open(out / 'rows.jsonl.gz', 'wt') as f:
        for r in rows: f.write(json.dumps(r, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)) + '\n')
    table = summarize(rows); pairs = summarize_pairs(rows); attribution = curl_attribution(rows)
    write_csv(out / 'pooling_spaces.csv', pairs); write_csv(out / 'curl_attribution.csv', attribution)
    cols = sorted({k for t in table for k in t}, key=lambda k: (k not in table[0], list(table[0]).index(k) if k in table[0] else 0, k))
    with (out / 'views.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); [w.writerow(t) for t in table]
    # Headline: max strict share over equal-weight soft pools and fp32 single-order judge views (hard votes and bf16
    # sources excluded from the strict headline because exact ties count as missing winners there); robust share over all.
    soft = [t for t in table if t['weighting'] == 'equal' and t['rule'] in ('prob', 'prob_first', 'prob_reverse', 'logit', 'logit_first', 'logit_reverse') and t['fp32_share'] == 1.]
    single = [t for t in table if t['scope'] == 'within' and t['rule'] in ('first', 'reverse') and t['fp32_share'] == 1.]
    eligible = soft + single
    head = max(eligible, key=lambda t: t['share_no_condorcet'])
    head_r = max([t for t in table if t['weighting'] != 'dirichlet' and not (t['scope'] == 'within' and t['rule'] in ('logit_average', 'average'))], key=lambda t: t['share_no_weak_condorcet_robust'])
    ref = [t for t in table if t['scope'] == 'within' and t['rule'] == 'logit_average']
    allpool = next((t for t in table if t['dataset'] == 'mt' and t['scope'] == 'pooled' and t['group'] == 'all' and t['rule'] == 'prob' and t['weighting'] == 'equal'), None)
    created = [t for t in table if t['scope'] == 'pooled' and t['weighting'] == 'equal' and t['created_no_weak_condorcet_robust'] is not None]
    metrics = dict(share_no_condorcet=head['share_no_condorcet'],
                   share_no_condorcet_view=f"{head['dataset']}/{head['scope']}/{head['group']}/{head['rule']}/{head['weighting']}",
                   share_no_weak_condorcet_robust_max=head_r['share_no_weak_condorcet_robust'],
                   share_no_weak_condorcet_robust_view=f"{head_r['dataset']}/{head_r['scope']}/{head_r['group']}/{head_r['rule']}/{head_r['weighting']}",
                   max_within_logit_average_share_no_condorcet_fp32=max((t['share_no_condorcet'] for t in ref if t['fp32_share'] == 1.), default=None),
                   max_within_logit_average_share_no_weak_condorcet_robust=max((t['share_no_weak_condorcet_robust'] for t in ref), default=None),
                   max_created_no_weak_condorcet_robust=max((t['created_no_weak_condorcet_robust'] for t in created), default=None),
                   label_agreement=allpool['label_agreement'] if allpool else None,
                   mt_all_judges_prob_share_no_condorcet=allpool['share_no_condorcet'] if allpool else None,
                   prompts=len(keys), views=len(table), rows=len(rows),
                   **{f'share_no_condorcet_{ds}': max((t['share_no_condorcet'] for t in eligible if t['dataset'] == ds), default=None) for ds in ('mt', 'alpaca')},
                   **{f'share_no_weak_condorcet_robust_{ds}_pooled_max': max((t['share_no_weak_condorcet_robust'] for t in table if t['dataset'] == ds and t['scope'] == 'pooled' and t['weighting'] == 'equal'), default=None) for ds in ('mt', 'alpaca')},
                   **{f'share_no_weak_condorcet_robust_{ds}_single_order_max': max((t['share_no_weak_condorcet_robust'] for t in table if t['dataset'] == ds and t['scope'] == 'within' and t['rule'] in ('first', 'reverse')), default=None) for ds in ('mt', 'alpaca')},
                   qwen35_pool_mt_prob_share_no_weak_condorcet_robust=next((t['share_no_weak_condorcet_robust'] for t in table if t['dataset'] == 'mt' and t['group'] == 'qwen3.5' and t['rule'] == 'prob' and t['weighting'] == 'equal'), None),
                   think_9b_logit_average_share_no_weak_condorcet_robust=next((t['share_no_weak_condorcet_robust'] for t in table if t['group'] == 'Qwen/Qwen3.5-9B+think' and t['rule'] == 'logit_average'), None),
                   max_created_cycle_robust_prob_vs_logit=max((t['share_created_cycle_robust'] for t in pairs if t['weighting'] == 'equal'), default=None),
                   max_created_no_weak_condorcet_robust_prob_vs_logit=max((t['share_created_no_weak_condorcet_robust'] for t in pairs if t['weighting'] == 'equal'), default=None),
                   max_removed_cycle_robust_prob_vs_logit=max((t['share_removed_cycle_robust'] for t in pairs if t['weighting'] == 'equal'), default=None),
                   logit_decomposition_max_error=max((t['max_decomposition_error'] for t in table if t.get('max_decomposition_error') is not None), default=None),
                   logit_pool_share_kappa_above_all_members_max=max((t['share_kappa_above_all_members'] for t in table if t.get('share_kappa_above_all_members') is not None), default=None),
                   **control,
                   lottery_fallback_matrices=sum(r.get('lottery_fallback', 0) for r in rows))
    state = dict(exploitability_E0=allpool['median_E0'] if allpool else None, regularized_gap_Etau=allpool['median_Etau'] if allpool else None,
                 cyclic_share_kappa=allpool['median_kappa'] if allpool else None, max_real_eigenvalue=None, oscillation_amplitude=None,
                 snapshot_sha256=sha, wall_seconds=time.time() - start, draws=args.draws,
                 scope='prompts within one view; views.csv has every view, the joint winner x cycle tables and the created-cycle conditionals')
    wall_h = (time.time() - start) / 3600
    (out / 'result.json').write_text(json.dumps(dict(metrics=metrics, state=state, cost=0., tracking_url=None, cpu_hours=wall_h * (os.cpu_count() or 1)), indent=1))
    prog.write(json.dumps(dict(fraction=1., metrics=metrics)) + '\n'); prog.close()
    print(json.dumps(metrics, indent=1))


if __name__ == '__main__':
    main()
