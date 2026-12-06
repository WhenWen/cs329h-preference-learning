"""R7 (node n18): pooled vs within-annotator-group cyclic share on human data
with annotator identities. Runs only on Iris CPU hosts.

Modes:
  control                      analytic and synthetic checks of the full pipeline
  partition --dataset D --partition G   per-group graphs vs matched pooled votes
  perpost                      summarize_from_feedback per-post matrices
  criteria                     summarize axis split: criteria as voters per (post, worker)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

from . import data as D
from . import stats as S
from sim.r2.graph import Graph

OUT = Path(os.environ.get('LOOP_RUN_DIR', 'r7-out'))
STATE_KEYS = ['exploitability_E0', 'regularized_gap_Etau', 'max_real_eigenvalue', 'oscillation_amplitude',
              'cyclic_share_kappa']
T0 = time.time()


def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, (np.bool_,)): return bool(x)
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    return x


def progress(fraction, metrics=None):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'progress.jsonl', 'a') as f:
        f.write(json.dumps({'fraction': float(fraction), 'metrics': clean(metrics or {}),
                            'elapsed_s': time.time() - T0}) + '\n')


def finish(metrics, state, ok=True, extra=None):
    st = {k: None for k in STATE_KEYS}; st.update(state)
    res = {'metrics': clean(metrics), 'state': clean(st), 'cost': 0.0, 'tracking_url': None,
           'wall_seconds': time.time() - T0, 'cost_note': 'CPU only: zero accelerator-hours'}
    if extra: res.update(clean(extra))
    (OUT / 'result.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res['metrics'], indent=1))
    if not ok:
        sys.exit(2)


def rdir():
    d = OUT / 'results' / '18'; d.mkdir(parents=True, exist_ok=True); return d

# ------------------------------------------------------------------ data

def key(*cols):
    def f(df):
        parts = [df[c].astype(object).where(df[c].notna(), 'NA').map(str) for c in cols]
        out = parts[0]
        for q in parts[1:]:
            out = out + '|' + q
        return out
    return f


# Permutation blocks for the random-split null: the unit that carries a group
# label and whose votes must stay together (one rating act / one voter).
# (block, stratum): labels are permuted across blocks within a stratum.
BLOCKS = {
    ('summarize', 'worker'): (key('worker', 'post'), None),
    ('summarize', 'batch'): (key('worker', 'post', 'batch'), None),
    ('axis', 'worker'): (key('worker', 'post'), None),
    ('axis', 'criterion'): (key('worker', 'post', 'criterion'), key('worker', 'post')),
    ('multipref', 'pool'): (key('evaluator', 'pool'), None),
    ('multipref', 'subject'): (key('prompt'), None),
    ('multipref', 'aspect'): (key('comparison', 'evaluator', 'pool', 'aspect'), key('comparison', 'evaluator', 'pool')),
}


def load(dataset, partition):
    if dataset == 'summarize':
        df = D.summarize_comparisons()
        df = df[df.a != df.b]
    elif dataset == 'axis':
        df = D.summarize_axis_votes()
        df = df[df.criterion.isin(D.AXIS_CRITERIA)] if partition == 'criterion' else df[df.criterion == 'overall']
        df = df[df.a != df.b]
    elif dataset == 'multipref':
        df = D.multipref_votes()
        df = df[df.aspect.isin(D.MP_ASPECTS)] if partition == 'aspect' else df[df.aspect == 'overall']
        df = df[df.a != df.b]  # a few comparisons pit a model against itself
    elif dataset == 'prism':
        df = D.prism_votes()
    else:
        raise ValueError(dataset)
    if partition not in df.columns:
        raise ValueError(f'{partition} not a column of {dataset}: {list(df.columns)}')
    df = df.reset_index(drop=True)
    df['cluster'] = df['cluster'].astype(object).where(df['cluster'].notna(), 'missing-cluster')
    blk, strat = BLOCKS.get((dataset, partition), (key('user'), None) if dataset == 'prism' else (None, None))
    if blk is None:
        raise ValueError(f'No permutation block defined for {dataset}/{partition}')
    df['perm_block'] = blk(df)
    df['perm_stratum'] = strat(df) if strat is not None else 'all'
    return df

# ------------------------------------------------------------- figures

def figure(rows, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not rows: return
    x = [r['group_kappa_excess'] for r in rows]; y = [r['pooled_kappa_excess'] for r in rows]
    s = np.array([r['votes'] for r in rows], float)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.scatter(x, y, s=20 + 180 * s / s.max(), c='#0072B2', alpha=.75, edgecolor='k', linewidth=.4)
    lim = [min(min(x), min(y), 0) - .01, max(max(x), max(y), 0) + .01]
    ax.plot(lim, lim, color='#555555', lw=.8, ls='--')
    ax.set_xlabel(r'within-group $\kappa$ excess over BT null')
    ax.set_ylabel(r'pooled $\kappa$ excess (matched votes)')
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(str(path) + '.png', dpi=200); fig.savefig(str(path) + '.pdf')
    plt.close(fig)

# --------------------------------------------------------------- modes

def run_partition(args):
    tag = f'{args.dataset}-{args.partition}-m{args.min_votes}'
    progress(0., {'stage': 'download'})
    df = load(args.dataset, args.partition)
    progress(.05, {'votes': len(df)})
    res = S.partition_analysis(df, args.partition, min_votes=args.min_votes, seed=args.seed, null=args.null,
                               matched=args.matched, boot=args.boot, boot_null=args.boot_null,
                               boot_matched=args.boot_matched, workers=args.workers, progress=progress,
                               perms=args.perms, block='perm_block', stratum='perm_stratum')
    d = rdir()
    pd.DataFrame(res['support']).to_csv(d / f'{tag}_support.csv', index=False)
    rows = res['groups']
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()} for r in rows]).to_csv(
        d / f'{tag}_groups.csv', index=False)
    (d / f'{tag}_result.json').write_text(json.dumps(clean(res), indent=1))
    figure(rows, d / f'r7_{tag}', f'R7 {args.dataset}: groups = {args.partition} (≥{args.min_votes} votes/edge)')
    pooled = res['pooled']
    metrics = {'dataset': args.dataset, 'partition': args.partition, 'min_votes': args.min_votes,
               'n_votes': res['n_votes'], 'n_items': len(res['items']), 'n_groups': len(res['labels']),
               'supported_groups': res['supported_groups'],
               'pooled_items': pooled.get('items'), 'pooled_edges': pooled.get('edges'),
               'pooled_kappa': pooled.get('kappa'), 'pooled_kappa_excess': pooled.get('kappa_excess'),
               'pooled_kappa_null_mean': pooled.get('kappa_null_mean'),
               'pooled_bt_loss_excess': pooled.get('bt_loss_excess'),
               'pooled_triangle_share': pooled.get('triangle_share'),
               'pooled_harmonic_share': pooled.get('harmonic_share'),
               'pooled_intransitive_triad_share': pooled.get('intransitive_triad_share'),
               'pooled_intransitive_triad_share_null': pooled.get('intransitive_triad_share_null'),
               'pooled_clique_size': pooled.get('clique_size'),
               'pooled_condorcet_winner': pooled.get('condorcet_winner'),
               'pooled_no_condorcet_null_prob': pooled.get('no_condorcet_null_prob'),
               'pooled_borda_outside_ml_support': pooled.get('borda_outside_ml_support'),
               'pooled_borda_outside_ml_support_null_mean': pooled.get('borda_outside_ml_support_null_mean'),
               'pooled_l1_borda_ml': pooled.get('l1_borda_ml'),
               'pooled_l1_borda_ml_null_mean': pooled.get('l1_borda_ml_null_mean')}
    for k in ['heterogeneity_gain', 'heterogeneity_gain_ci_low', 'heterogeneity_gain_ci_high',
              'bootstrap_standard_error', 'posterior_positive_normal_approx', 'bootstrap_replicates',
              'bootstrap_group_skips', 'group_kappa_excess_mean', 'pooled_matched_kappa_excess_mean',
              'group_kappa_mean', 'pooled_matched_kappa_mean', 'group_intransitive_triad_share_mean',
              'group_intransitive_triad_excess_mean', 'heterogeneity_gain_vs_random',
              'heterogeneity_gain_vs_random_ci_low', 'heterogeneity_gain_vs_random_ci_high',
              'random_split_gain_mean', 'random_split_gain_sd', 'random_split_gain_q025', 'random_split_gain_q975',
              'random_split_p_value', 'random_split_permutations', 'random_split_blocks',
              'random_split_supported_groups_mean']:
        metrics[k] = res.get(k)
    ok = res['supported_groups'] >= 2
    if not ok:
        print(f'UNSUPPORTED: {res["supported_groups"]} supported groups (< 2) for {tag}', file=sys.stderr)
    progress(1., {'heterogeneity_gain': metrics['heterogeneity_gain']})
    finish(metrics, {'cyclic_share_kappa': pooled.get('kappa')}, ok,
           {'provenance': {k: list(v) for k, v in D.SOURCES.items()}})


def run_perpost(args):
    """Primary R7 analysis: census of posts with >= 3 compared summaries (q0030:
    the fixed sample is every such post; the rule is committed, the list is written out)."""
    from . import perpost as PP
    progress(0., {'stage': 'download'})
    df = D.summarize_comparisons()
    df = df[df.ta != df.tb].copy()
    df['post'] = df['post'].astype(object).where(df['post'].notna(), 'missing-post')
    posts, meta = [], []
    for post, g in df.groupby('post', sort=True):
        if len(set(g.ta) | set(g.tb)) >= 3:
            posts.append({'a': g.ta.to_numpy(), 'b': g.tb.to_numpy(), 'y': g.y.to_numpy(float),
                          'w': g.worker.to_numpy(), 'batch': g.batch.to_numpy()})
            meta.append({'post': post, 'source': g.source.iloc[0], 'hf_split': g.hf_split.iloc[0]})
    if args.nshards > 1:
        keep = [k for k, m in enumerate(meta) if int(D.h(str(m['post'])), 16) % args.nshards == args.shard]
        posts = [posts[k] for k in keep]; meta = [meta[k] for k in keep]
    d = rdir()
    sfx = '' if args.nshards == 1 else f'_shard{args.shard}of{args.nshards}'
    pd.DataFrame(meta).to_csv(d / f'perpost_sample_list{sfx}.csv', index=False)
    progress(.05, {'posts_with_3_summaries': len(posts)})
    seeds = [int(x.generate_state(1)[0]) for x in np.random.SeedSequence([args.seed, 30]).spawn(len(posts))]
    out = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for start in range(0, len(posts), 2000):
            out.extend(ex.map(PP.job, [(posts[k], seeds[k], args.reps, args.dboot) for k in range(start, min(start + 2000, len(posts)))],
                              chunksize=16))
            progress(.05 + .85 * len(out) / max(len(posts), 1), {'posts_done': len(out)})
    t = pd.DataFrame([dict(**meta[k], **r) for k, r in enumerate(out)])
    t.to_csv(d / f'perpost_rows{sfx}.csv', index=False)
    tri = t[t.triangles > 0]
    m = {'posts_with_3_summaries': len(t), 'posts_with_triangle': len(tri),
         'triangles': int(tri.triangles.sum()), 'paired_triangles': int(tri.paired_triangles.sum()),
         'posts_with_paired_triangles': int((tri.paired_triangles > 0).sum()),
         'votes_per_edge_median': float(np.median(t.votes / t.edges)),
         'votes_per_edge_mean': float((t.votes.sum() / t.edges.sum())),
         'workers_per_post_median': float(t.workers.median()),
         'coverage_sufficient': bool(len(tri) >= 30)}
    for src_name, g in t.groupby('source'):
        m[f'posts_with_triangle_{src_name}'] = int((g.triangles > 0).sum())
        m[f'any_cycle_share_{src_name}'] = float(g.any_cycle.astype(bool).mean())
    npair = tri.paired_triangles.sum()

    def gain(t, null, debias=False):
        n = t.paired_triangles.sum()
        raw = (t.obs_mixed - t[f'{null}_mixed']).sum() - (t.obs_within - t[f'{null}_within']).sum()
        if debias:
            raw -= t[f'{null}_gain_bias'].sum()
        return raw / n
    primary = 'rum_l0.1'
    for lam in ['0.1', '0.01']:
        m[f'gain_vs_rum_l{lam}_debiased'] = float(gain(tri, f'rum_l{lam}', True))
        m[f'gain_bias_rum_l{lam}'] = float(tri[f'rum_l{lam}_gain_bias'].sum() / npair)
    for null in ['rum_l0.1', 'rum_l0.01', 'rum0', 'ind_l0.1', 'ind_l0.01']:
        m[f'mixed_rate_{null}_null'] = float(tri[f'{null}_mixed'].sum() / npair)
        m[f'within_rate_{null}_null'] = float(tri[f'{null}_within'].sum() / npair)
        m[f'gain_vs_{null}'] = float(gain(tri, null))
        m[f'majority_cyclic_triangle_share_{null}_null'] = float(tri[f'{null}_majority_cyclic'].sum() / tri.triangles.sum())
    m['within_worker_cyclic_rate'] = float(tri.obs_within.sum() / npair)
    m['mixed_worker_cyclic_rate'] = float(tri.obs_mixed.sum() / npair)
    m['mixed_worker_cyclic_excess_rum'] = float((tri.obs_mixed - tri[f'{primary}_mixed']).sum() / npair)
    m['majority_cyclic_triangle_share'] = float(tri.obs_majority_cyclic.sum() / tri.triangles.sum())
    # Decision-bearing null: RUM(0), the most cycle-prone homogeneous RUM/BT
    # population (control: fitted-s nulls are biased positive even after a
    # one-step double-bootstrap correction).
    primary = 'rum0'
    g0 = float(gain(tri, primary))
    rng = np.random.default_rng(args.seed)
    bs = np.array([gain(tri.iloc[rng.integers(0, len(tri), len(tri))], primary) for _ in range(args.boot)])
    cent = bs - bs.mean()
    key = 'shard_' if args.nshards > 1 else ''
    m.update({key + 'heterogeneity_gain': g0, key + 'heterogeneity_gain_ci_low': float(g0 + np.quantile(cent, .025)),
              key + 'heterogeneity_gain_ci_high': float(g0 + np.quantile(cent, .975)),
              'bootstrap_standard_error': float(bs.std(ddof=1)), 'bootstrap_replicates': args.boot,
              'heterogeneity_gain_null': 'RUM(0) (conservative); fitted-s versions in gain_vs_* fields'})
    if args.nshards > 1:
        m['heterogeneity_gain'] = None
    # Sufficient sums so shards combine by arithmetic: per post n_p = numerator, d_p = paired triangles.
    for null, deb in [('rum0', False), ('rum_l0.1', True), ('rum_l0.1', False)]:
        nm = f'{null}{"_debiased" if deb else ""}'
        n_p = (tri.obs_mixed - tri[f'{null}_mixed']) - (tri.obs_within - tri[f'{null}_within'])
        if deb: n_p = n_p - tri[f'{null}_gain_bias']
        d_p = tri.paired_triangles
        m.update({f'sum_num_{nm}': float(n_p.sum()), f'sum_den': float(d_p.sum()),
                  f'S_nn_{nm}': float((n_p ** 2).sum()), f'S_nd_{nm}': float((n_p * d_p).sum()),
                  'S_dd': float((d_p ** 2).sum()), 'n_posts_with_triangle': int(len(tri))})
    # q0039 flags; denominator = every post in the census.
    m['any_cycle_share_all_posts'] = float(t.any_cycle.astype(bool).mean())
    m['top_cycle_share_all_posts'] = float(t.top_cycle.astype(bool).mean())
    comp = t[t.complete.astype(bool)]
    m['complete_posts'] = len(comp)
    for ws in ['strict', 'weak_only', 'none']:
        for cy in [True, False]:
            m[f'joint_{ws}_{"cycle" if cy else "nocycle"}'] = int(((comp.winner_status == ws) & (comp.any_cycle.astype(bool) == cy)).sum())
    m['share_no_weak_winner_complete'] = float((comp.winner_status == 'none').mean()) if len(comp) else None
    m['share_no_strict_winner_complete'] = float((comp.winner_status != 'strict').mean()) if len(comp) else None
    m['share_any_cycle_complete'] = float(comp.any_cycle.astype(bool).mean()) if len(comp) else None
    if len(comp) and 'm_borda_outside_ml_support' in comp:
        m['share_borda_outside_ml_complete'] = float(comp.m_borda_outside_ml_support.astype(bool).mean())
    # Split-half (select on A, measure on B).
    A = t.halfA_any_cycle.fillna(False).astype(bool); B = t.halfB_any_cycle.fillna(False).astype(bool)
    m['split_half_cycle_B_given_A'] = float(B[A].mean()) if A.any() else None
    m['split_half_cycle_B_given_notA'] = float(B[~A].mean()) if (~A).any() else None
    m['split_half_posts_cycle_A'] = int(A.sum())
    # Memory check (within-worker triples within one batch vs spanning batches).
    if 'xb_paired_triangles' in tri:
        n = tri.xb_paired_triangles.sum()
        m['memory_check_cross_minus_same_batch'] = float((tri.xb_cross_rate_sum.sum() - tri.xb_same_rate_sum.sum()) / max(n, 1))
        m['memory_check_paired_triangles'] = int(n)
        m['same_batch_within_cyclic_rate'] = float(tri.same_batch_rate_sum_all.sum() / max(tri.same_batch_triangles.sum(), 1))
        m['cross_batch_within_cyclic_rate'] = float(tri.cross_batch_rate_sum_all.sum() / max(tri.cross_batch_triangles.sum(), 1))
    (d / f'perpost_result{sfx}.json').write_text(json.dumps(clean(m), indent=1))
    figure_perpost(m, d / 'r7_perpost_cycle_rates')
    progress(1., m)
    finish(m, {'cyclic_share_kappa': None}, m['posts_with_3_summaries'] > 0,
           {'definitions': {
               'heterogeneity_gain': 'per-post analogue of n10: (mixed-worker vote-triple cycle rate - RUM(0) null) - (within-worker rate - its null, 0), paired on triangles with both; post bootstrap. RUM(0) is the most cycle-prone homogeneous null, so this is conservative. gain_vs_<null> are fitted-s versions (biased positive per control), gain_vs_rum_l*_debiased with one-step double-bootstrap correction',
               'combine_shards': 'G = sum(sum_num_rum0)/sum(sum_den); Var(G) ~ sum(S_nn - 2 G S_nd + G^2 S_dd)/sum(sum_den)^2 (post bootstrap, linearized); 95% interval G +- 1.96 sqrt(Var)',
               'RUM null': 'per (worker, post) one ranking u = s + Gumbel applied to all that worker\'s comparisons on the post, real worker-by-pair assignment, 1000 reps; s = ridge BT fit of the post (lambda 0.1 primary, 0.01) or 0',
               'IND null': 'every vote an independent BT(s) draw, same counts',
               'sample': 'census: every post with >= 3 distinct compared summaries; list in perpost_sample_list.csv'}})


def figure_perpost(m, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = ['within\nworker', 'mixed\nobserved', 'mixed\nRUM(s) null', 'mixed\nRUM(0) null', 'mixed\nindep. BT null']
    vals = [m['within_worker_cyclic_rate'], m['mixed_worker_cyclic_rate'], m['mixed_rate_rum_l0.1_null'],
            m['mixed_rate_rum0_null'], m['mixed_rate_ind_l0.1_null']]
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.bar(range(5), vals, color=['#0072B2', '#D55E00', '#999999', '#CCCCCC', '#E69F00'], edgecolor='k', linewidth=.4)
    ax.set_xticks(range(5)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel('cycle rate of vote triples'); ax.set_title('R7 per-post triangles (summarize_from_feedback)', fontsize=9)
    fig.tight_layout(); fig.savefig(str(path) + '.png', dpi=200); fig.savefig(str(path) + '.pdf'); plt.close(fig)


def run_mp_pairs(args):
    """MultiPref pair-level heterogeneity: 2 crowd + 2 expert annotators per pair.
    Disagreement within crowd, within expert, and across; per aspect."""
    progress(0., {'stage': 'download'})
    df = D.multipref_votes()
    rows = []
    for (comp, aspect), g in df.groupby(['comparison', 'aspect'], sort=False):
        recs = list(zip(g.pool, g.y))
        for x in range(len(recs)):
            for z in range(x + 1, len(recs)):
                kind = 'crowd-crowd' if recs[x][0] == recs[z][0] == 'crowd' else (
                    'expert-expert' if recs[x][0] == recs[z][0] == 'expert' else 'crowd-expert')
                rows.append((comp, aspect, kind, float(recs[x][1] != recs[z][1]),
                             float(abs(recs[x][1] - recs[z][1]) == 1)))
    t = pd.DataFrame(rows, columns=['comparison', 'aspect', 'kind', 'disagree', 'opposite'])
    d = rdir(); t.groupby(['aspect', 'kind'])[['disagree', 'opposite']].agg(['mean', 'count']).to_csv(d / 'multipref_pair_disagreement.csv')
    m = {'pairs': len(t), 'comparisons': int(t.comparison.nunique())}
    rng = np.random.default_rng(args.seed)
    comps = t.comparison.unique()
    for aspect, g in t.groupby('aspect'):
        def stat(g):
            r = g.groupby('kind').opposite.mean()
            return r.get('crowd-expert', np.nan) - .5 * (r.get('crowd-crowd', np.nan) + r.get('expert-expert', np.nan))
        v = stat(g)
        for kind, gg in g.groupby('kind'):
            m[f'{aspect}_{kind}_opposite_rate'] = float(gg.opposite.mean())
            m[f'{aspect}_{kind}_disagree_rate'] = float(gg.disagree.mean())
        idx = {c: k for k, c in enumerate(g.comparison.unique())}
        code = g.comparison.map(idx).to_numpy(); nc = len(idx)
        bs = []
        for _ in range(args.boot):
            wts = rng.poisson(1., nc)[code]
            gg = g.assign(w=wts)
            r = gg.groupby('kind').apply(lambda x: np.average(x.opposite, weights=x.w) if x.w.sum() > 0 else np.nan, include_groups=False)
            bs.append(r.get('crowd-expert') - .5 * (r.get('crowd-crowd') + r.get('expert-expert')))
        bs = np.array(bs, float); c = bs - np.nanmean(bs)
        m[f'{aspect}_cross_minus_within_opposite'] = float(v)
        m[f'{aspect}_cross_minus_within_ci_low'] = float(v + np.nanquantile(c, .025))
        m[f'{aspect}_cross_minus_within_ci_high'] = float(v + np.nanquantile(c, .975))
    # Aspect conflict within one annotation (criteria disagreeing on the same pair).
    wide = df.pivot_table(index=['comparison', 'evaluator', 'pool'], columns='aspect', values='y', aggfunc='first').dropna()
    asp = [a for a in D.MP_ASPECTS if a in wide]
    strict = wide[asp].replace(.5, np.nan)
    m['annotations_with_opposite_aspects_share'] = float(((strict == 1).any(axis=1) & (strict == 0).any(axis=1)).mean())
    m['heterogeneity_gain'] = None
    (d / 'multipref_pairs_result.json').write_text(json.dumps(clean(m), indent=1))
    finish(m, {'cyclic_share_kappa': None}, len(t) > 0,
           {'definitions': {'cross_minus_within_opposite': 'rate of opposite strict preferences between a crowd and an expert annotator of the same pair, minus the mean of the crowd-crowd and expert-expert rates; comparison bootstrap',
                            'heterogeneity_gain': 'not defined: MultiPref has 2 responses per prompt, so no per-prompt cycle exists'}})


def run_criteria(args):
    """Axis split: per (post, worker), criteria accuracy/coverage/coherence as
    voters over the summaries rated; P_ij = share of criteria preferring i."""
    progress(0., {'stage': 'download'})
    r = D.summarize_axis_ratings()
    rng = np.random.default_rng(args.seed)
    rows = []
    for (post, worker), g in r.groupby(['post', 'worker'], sort=False):
        g = g.drop_duplicates('th').dropna(subset=D.AXIS_CRITERIA)
        if len(g) < 3: continue
        X = g[D.AXIS_CRITERIA].to_numpy(float)  # items x criteria
        Xo = g[['overall'] + D.AXIS_CRITERIA].dropna().to_numpy(float) if g.overall.notna().all() else None
        def P_of(X, w):
            cmp = np.sign(X[:, None, :] - X[None, :, :])  # i x j x c
            return ((cmp > 0) + .5 * (cmp == 0)) @ w
        n = len(X)
        st = S.matrix_stats(P_of(X, np.ones(3) / 3))
        tie_free = all(len(set(X[:, c])) == n for c in range(3))
        rec = {'post': post, 'worker': worker, 'items': n, 'tie_free': tie_free,
               **{'eq_' + k: v for k, v in st.items()}}
        if Xo is not None and len(Xo) == n:
            st4 = S.matrix_stats(P_of(Xo, np.ones(4) / 4))
            rec.update({'with_overall_' + k: v for k, v in st4.items()})
        W = rng.dirichlet(np.ones(3), args.dirichlet)
        dst = [S.condorcet_cycle(P_of(X, w)) for w in W]
        rec['dirichlet_no_condorcet_share'] = 1 - float(np.mean([x['condorcet_winner'] for x in dst]))
        rec['dirichlet_majority_cycle_share'] = float(np.mean([x['majority_cycle'] for x in dst]))
        rows.append(rec)
    t = pd.DataFrame(rows)
    d = rdir(); t.to_csv(d / 'axis_criteria_matrices.csv', index=False)
    metrics = {'matrices': len(t), 'posts': int(t.post.nunique()) if len(t) else 0,
               'share_no_condorcet': float((~t.eq_condorcet_winner.astype(bool)).mean()),
               'share_no_weak_condorcet': float((~t.eq_weak_condorcet_winner.astype(bool)).mean()),
               'share_majority_cycle': float(t.eq_majority_cycle.astype(bool).mean()),
               'share_all_criteria_tie_free': float(t.tie_free.mean()),
               'share_majority_cycle_tie_free': float(t[t.tie_free].eq_majority_cycle.astype(bool).mean()) if t.tie_free.any() else None,
               'share_borda_outside_ml_support': float(t.eq_borda_outside_ml_support.astype(bool).mean()),
               'mean_l1_borda_ml': float(t.eq_l1_borda_ml.mean()),
               'dirichlet_share_no_condorcet': float(t.dirichlet_no_condorcet_share.mean()),
               'dirichlet_share_majority_cycle': float(t.dirichlet_majority_cycle_share.mean())}
    for ws in ['strict', 'weak_only', 'none']:
        for cy in [True, False]:
            metrics[f'joint_{ws}_{"cycle" if cy else "nocycle"}'] = int(((t.eq_winner_status == ws) & (t.eq_any_cycle.astype(bool) == cy)).sum())
    metrics['share_any_cycle'] = float(t.eq_any_cycle.astype(bool).mean())
    metrics['share_top_cycle'] = float(t.eq_top_cycle.astype(bool).mean())
    if 'with_overall_condorcet_winner' in t:
        tt = t.dropna(subset=['with_overall_condorcet_winner'])
        metrics['with_overall_share_no_condorcet'] = float((~tt.with_overall_condorcet_winner.astype(bool)).mean())
        metrics['with_overall_share_majority_cycle'] = float(tt.with_overall_majority_cycle.astype(bool).mean())
        metrics['with_overall_share_no_weak_condorcet'] = float((~tt.with_overall_weak_condorcet_winner.astype(bool)).mean())
    (d / 'axis_criteria_result.json').write_text(json.dumps(clean(metrics), indent=1))
    metrics['heterogeneity_gain'] = None
    finish(metrics, {'cyclic_share_kappa': None}, len(t) > 0,
           {'definitions': {'heterogeneity_gain': 'not defined for the criteria-matrix arm'}})

# --------------------------------------------------------------- control

def synth(groups_utils, votes, rng, ties=0.):
    rows = []
    n = groups_utils.shape[1]
    for g, u in enumerate(groups_utils):
        for i in range(n):
            for j in range(i + 1, n):
                p = 1 / (1 + np.exp(-(u[i] - u[j])))
                k = rng.binomial(votes, p)
                for v in range(votes):
                    rows.append((f'm{i}', f'm{j}', 1.0 if v < k else 0.0, f'g{g}', f'c{g}-{i}-{j}-{v % 7}'))
    return pd.DataFrame(rows, columns=['a', 'b', 'y', 'grp', 'cluster'])


def _calib_job(job):
    spread, votes, groups, seed = job
    rng = np.random.default_rng(seed)
    u = np.linspace(-spread, spread, 6)
    df = synth(np.tile(u, (groups, 1)), votes, rng)
    r = S.partition_analysis(df, 'grp', min_votes=1, seed=seed, null=400, matched=32, boot=0)
    g = r['groups']
    # Oracle: kappa of the same group data vs a null drawn from the TRUE p.
    from sim.r2.graph import categorical
    items, edges, edge, cell = S.encode(df[df.grp == 'g0'])
    c = S.tally(edge * 3 + cell, np.ones(len(edge)), len(edges) * 3).reshape(-1, 3).astype(int)
    graph = Graph.build(items, edges, c.sum(1))
    ptrue = 1 / (1 + np.exp(-(u[edges[:, 0]] - u[edges[:, 1]])))
    oracle_null = float(graph.decompose(graph.logits(categorical(c.sum(1), ptrue, np.zeros(len(c)), rng, 400))).mean())
    return {'gain': r['heterogeneity_gain'],
            'group_kappa': np.mean([x['group_kappa'] for x in g]),
            'group_null': np.mean([x['group_kappa_null_mean'] for x in g]),
            'pooled_kappa': np.mean([x['pooled_kappa'] for x in g]),
            'pooled_null': np.mean([x['pooled_kappa_null_mean'] for x in g]),
            'g0_kappa': g[0]['group_kappa'], 'g0_oracle_null': oracle_null}


def calibrate(args, rng):
    """Homogeneous BT groups (no heterogeneity): distribution of every term."""
    out = {}
    settings = [(1., 120, 4), (1., 1000, 4), (.3, 120, 4), (2., 120, 8)]
    jobs = [(s, v, g, 1000 * k + rep) for k, (s, v, g) in enumerate(settings) for rep in range(args.calibrate)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(_calib_job, jobs, chunksize=4))
    for k, (s, v, g) in enumerate(settings):
        t = pd.DataFrame(res[k * args.calibrate:(k + 1) * args.calibrate])
        key = f'calib_s{s}_v{v}_g{g}'
        for col in t.columns:
            out[f'{key}_{col}_mean'] = float(t[col].mean())
        out[f'{key}_gain_sd'] = float(t['gain'].std(ddof=1))
        out[f'{key}_gain_mcse'] = float(t['gain'].std(ddof=1) / np.sqrt(len(t)))
    return out


def run_control(args):
    rng = np.random.default_rng(0); m = {}
    # 1. Exact BT logits on a sparse random graph have zero cyclic share.
    n = 9; e = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < .6]
    g = Graph.build([str(k) for k in range(n)], np.array(e), rng.integers(50, 400, len(e)))
    u = rng.normal(0, 1, n)
    m['control_bt_kappa'] = float(g.decompose(np.array([u[i] - u[j] for i, j in e])))
    # 2. Condorcet paradox matrix.
    P = np.array([[.5, 2 / 3, 1 / 3], [1 / 3, .5, 2 / 3], [2 / 3, 1 / 3, .5]])
    st = S.matrix_stats(P); ml = S.maximal_lottery(P)
    m['paradox_condorcet_winner'] = st['condorcet_winner']; m['paradox_cycle'] = st['majority_cycle']
    m['paradox_ml_max_dev_from_uniform'] = float(np.abs(ml - 1 / 3).max())
    progress(.1, m)
    # 3. Homogeneous BT groups (independent votes): gain ~ 0 and ~ random splits.
    u = np.linspace(-1, 1, 6)
    hom = synth(np.tile(u, (4, 1)), 120, rng); hom['blk'] = np.arange(len(hom)).astype(str)
    r = S.partition_analysis(hom, 'grp', min_votes=50, null=400, matched=64, boot=args.boot,
                             boot_null=64, boot_matched=8, workers=args.workers, perms=args.perms or 100,
                             block='blk')
    m.update({'homogeneous_gain': r['heterogeneity_gain'], 'homogeneous_gain_se': r['bootstrap_standard_error'],
              'homogeneous_gain_ci_low': r['heterogeneity_gain_ci_low'],
              'homogeneous_gain_ci_high': r['heterogeneity_gain_ci_high'],
              'homogeneous_random_split_p': r['random_split_p_value'],
              'homogeneous_gain_vs_random': r['heterogeneity_gain_vs_random']})
    progress(.3, m)
    # 4. Planted heterogeneity: three BT groups with rotated utilities.
    base = np.array([2., 0., -2., 1., -1., .5])
    rot = np.stack([base, base[[1, 2, 0, 4, 5, 3]], base[[2, 0, 1, 5, 3, 4]]])
    het = synth(rot, 120, rng); het['blk'] = np.arange(len(het)).astype(str)
    r2 = S.partition_analysis(het, 'grp', min_votes=50, null=400, matched=64, boot=args.boot,
                              boot_null=64, boot_matched=8, workers=args.workers, perms=args.perms or 100,
                              block='blk')
    m.update({'planted_gain': r2['heterogeneity_gain'], 'planted_gain_ci_low': r2['heterogeneity_gain_ci_low'],
              'planted_gain_ci_high': r2['heterogeneity_gain_ci_high'],
              'planted_random_split_p': r2['random_split_p_value'],
              'planted_gain_vs_random': r2['heterogeneity_gain_vs_random'],
              'planted_pooled_no_condorcet': not r2['pooled'].get('condorcet_winner', True)})
    progress(.5, m)
    # 5. Rater-coupled but homogeneous: every rater ranks all items by one
    # Plackett-Luce(u) draw (pairwise marginals exactly BT(u), but each rater's
    # votes are transitive). Groups are random sets of raters. Per-edge matched
    # pooling breaks the coupling; the random-split null keeps it.
    rows = []
    for rater in range(4 * 110):
        order = np.argsort(-(u + rng.gumbel(size=6)))
        rank = np.empty(6, int); rank[order] = np.arange(6)
        for i in range(6):
            for j in range(i + 1, 6):
                rows.append((f'm{i}', f'm{j}', 1.0 if rank[i] < rank[j] else 0.0, f'g{rater % 4}', f'r{rater}'))
    cpl = pd.DataFrame(rows, columns=['a', 'b', 'y', 'grp', 'cluster']); cpl['blk'] = cpl['cluster']
    r3 = S.partition_analysis(cpl, 'grp', min_votes=50, null=400, matched=64, boot=args.boot,
                              boot_null=64, boot_matched=8, workers=args.workers, perms=args.perms or 100,
                              block='blk')
    m.update({'coupled_gain': r3['heterogeneity_gain'], 'coupled_gain_ci_low': r3['heterogeneity_gain_ci_low'],
              'coupled_gain_ci_high': r3['heterogeneity_gain_ci_high'],
              'coupled_group_kappa_excess': r3['group_kappa_excess_mean'],
              'coupled_random_split_mean': r3['random_split_gain_mean'],
              'coupled_random_split_p': r3['random_split_p_value'],
              'coupled_gain_vs_random': r3['heterogeneity_gain_vs_random']})
    progress(.7, m)
    # 6. Per-post paired contrast: homogeneous vs heterogeneous workers.
    def posts(hetero, k=600):
        out = []
        for p in range(k):
            uu0 = rng.normal(0, 1, 4)
            a, b, y, w = [], [], [], []
            for wk in range(3):
                uu = uu0 if not hetero else np.roll(uu0, wk) * 2
                for i in range(4):
                    for j in range(i + 1, 4):
                        for rep in range(2):
                            a.append(f's{i}'); b.append(f's{j}'); w.append(f'w{wk}')
                            y.append(float(rng.random() < 1 / (1 + np.exp(-(uu[i] - uu[j])))))
            out.append({'a': np.array(a), 'b': np.array(b), 'y': np.array(y), 'w': np.array(w)})
        return out
    for name, hetero in [('perpost_homogeneous', False), ('perpost_heterogeneous', True)]:
        rr = pd.DataFrame([S.post_paired(p) for p in posts(hetero)])
        def est(t): return (t.mixed_rate_sum.sum() - t.within_rate_sum.sum()) / t.paired_triangles.sum()
        bs = [est(rr.iloc[rng.integers(0, len(rr), len(rr))]) for _ in range(300)]
        m[name + '_gain'] = float(est(rr)); m[name + '_gain_se'] = float(np.std(bs, ddof=1))
    # 7. q0038 RUM null on synthetic posts: transitive workers sharing one RUM
    # (gain should not be positive) vs workers with rotated utilities (positive).
    from . import perpost as PP
    def rum_posts(hetero, k=300):
        out = []
        for p in range(k):
            s0 = rng.normal(0, 1, 4)
            a, b, y, w = [], [], [], []
            for wk in range(3):
                uu = (np.roll(s0, wk) * 2 if hetero else s0) + rng.gumbel(size=4)
                for i in range(4):
                    for j in range(i + 1, 4):
                        a.append(f's{i}'); b.append(f's{j}'); w.append(f'w{wk}'); y.append(float(uu[i] > uu[j]))
            out.append({'a': np.array(a), 'b': np.array(b), 'y': np.array(y), 'w': np.array(w)})
        return out
    for name, hetero in [('rum_homogeneous', False), ('rum_heterogeneous', True)]:
        rr = pd.DataFrame([PP.analyze(p, R=200, seed=k, B=100) for k, p in enumerate(rum_posts(hetero))])
        def g(t): return ((t.obs_mixed - t['rum_l0.1_mixed']).sum() - (t.obs_within - t['rum_l0.1_within']).sum()
                          - t['rum_l0.1_gain_bias'].sum()) / t.paired_triangles.sum()
        def g0(t): return ((t.obs_mixed - t['rum0_mixed']).sum() - (t.obs_within - t['rum0_within']).sum()) / t.paired_triangles.sum()
        m[name + '_gain_uncorrected'] = float(((rr.obs_mixed - rr['rum_l0.1_mixed']).sum() - (rr.obs_within - rr['rum_l0.1_within']).sum()) / rr.paired_triangles.sum())
        m[name + '_gain_rum0'] = float(g0(rr))
        m[name + '_gain_rum0_se'] = float(np.std([g0(rr.iloc[rng.integers(0, len(rr), len(rr))]) for _ in range(300)], ddof=1))
        bs = [g(rr.iloc[rng.integers(0, len(rr), len(rr))]) for _ in range(300)]
        m[name + '_gain'] = float(g(rr)); m[name + '_gain_se'] = float(np.std(bs, ddof=1))
        m[name + '_obs_mixed_rate'] = float(rr.obs_mixed.sum() / rr.paired_triangles.sum())
        m[name + '_rum_null_mixed_rate'] = float(rr['rum_l0.1_mixed'].sum() / rr.paired_triangles.sum())
    m['heterogeneity_gain'] = m['homogeneous_gain']
    if args.calibrate:
        m.update(calibrate(args, rng))
    checks = {
        'bt_kappa_zero': abs(m['control_bt_kappa']) < 1e-10,
        'paradox': (not m['paradox_condorcet_winner']) and m['paradox_cycle'] and m['paradox_ml_max_dev_from_uniform'] < 1e-6,
        'homogeneous_vs_random': m['homogeneous_random_split_p'] > .01,
        'planted_detected': m['planted_gain_ci_low'] > 0 and m['planted_random_split_p'] < .05,
        'coupled_vs_random': m['coupled_random_split_p'] > .01,
        'perpost_homogeneous_zero': abs(m['perpost_homogeneous_gain']) < 4 * m['perpost_homogeneous_gain_se'],
        'perpost_heterogeneous_positive': m['perpost_heterogeneous_gain'] > 4 * m['perpost_heterogeneous_gain_se'],
        'rum0_homogeneous_not_positive': m['rum_homogeneous_gain_rum0'] < 3 * m['rum_homogeneous_gain_rum0_se'],
        'rum0_heterogeneous_positive': m['rum_heterogeneous_gain_rum0'] > 3 * m['rum_heterogeneous_gain_rum0_se'],
    }
    if args.calibrate:
        key = 'calib_s1.0_v120_g4'
        checks['calibration_unbiased'] = abs(m[f'{key}_gain_mean']) < 4 * m[f'{key}_gain_mcse']
    m.update({'check_' + k: bool(v) for k, v in checks.items()})
    ok = all(checks.values())
    m['all_checks_pass'] = bool(ok)
    progress(1., m)
    finish(m, {'cyclic_share_kappa': None}, ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['control', 'partition', 'perpost', 'criteria', 'mp-pairs'])
    ap.add_argument('--dataset', default='summarize')
    ap.add_argument('--partition', default='worker')
    ap.add_argument('--min-votes', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--null', type=int, default=1000)
    ap.add_argument('--matched', type=int, default=128)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--boot-null', type=int, default=128)
    ap.add_argument('--boot-matched', type=int, default=16)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--lams', type=float, nargs='+', default=[.1, 1.])
    ap.add_argument('--dirichlet', type=int, default=1000)
    ap.add_argument('--calibrate', type=int, default=0)
    ap.add_argument('--perms', type=int, default=0)
    ap.add_argument('--reps', type=int, default=1000)
    ap.add_argument('--dboot', type=int, default=200)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {'control': run_control, 'partition': run_partition, 'perpost': run_perpost,
     'criteria': run_criteria, 'mp-pairs': run_mp_pairs}[args.mode](args)


if __name__ == '__main__':
    main()
