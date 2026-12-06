"""R7 statistics: per-group observed comparison graphs (as n10), matched pooled
contrasts, decision-relevant statistics with a parametric BT null, cluster
bootstrap, and per-post (per-context) matrices."""
from concurrent.futures import ProcessPoolExecutor
import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.special import ndtr
from sim.r2.graph import Graph, contrast, categorical

# ----------------------------------------------------------------- encoding

def encode(df):
    """Global item list, upper-triangle edges, per-row edge index and outcome
    cell (0 = lower-index item wins, 1 = tie, 2 = higher-index item wins)."""
    y = df['y'].to_numpy(float)
    if not np.all(np.isin(y, [0., .5, 1.])):
        raise ValueError('Outcomes must be 0, 0.5 or 1')
    if np.any(df['a'].to_numpy() == df['b'].to_numpy()):
        raise ValueError('Self comparison in vote table')
    items = sorted(set(df['a']) | set(df['b']))
    idx = {m: k for k, m in enumerate(items)}
    ia = df['a'].map(idx).to_numpy(); ib = df['b'].map(idx).to_numpy()
    swap = ia > ib
    lo = np.where(swap, ib, ia); hi = np.where(swap, ia, ib); yy = np.where(swap, 1 - y, y)
    cell = np.where(yy == 1, 0, np.where(yy == 0, 2, 1))
    n = len(items)
    uniq, edge = np.unique(lo * n + hi, return_inverse=True)
    edges = np.stack([uniq // n, uniq % n], axis=1)
    return items, edges, edge, cell


def tally(code, weights, size):
    return np.bincount(code, weights=weights, minlength=size)

# ------------------------------------------------------- decision statistics

def maximal_lottery(P):
    """Maximal lottery of the symmetric zero-sum game A = P - 1/2 (as sim/r3/dyn.py)."""
    A = P - .5; n = len(A)
    c = np.zeros(n + 1); c[-1] = 1.
    res = linprog(c, A_ub=np.hstack([A, -np.ones((n, 1))]), b_ub=np.zeros(n),
                  A_eq=np.concatenate([np.ones(n), [0.]])[None], b_eq=[1.],
                  bounds=[(0, None)] * n + [(None, None)], method='highs')
    if res.status != 0:
        raise RuntimeError(f'Maximal lottery LP failed: {res.message}')
    p = np.clip(res.x[:n], 0, None)
    return p / p.sum()


def condorcet_cycle(P):
    """Fast: strict Condorcet winner present, strict-majority 3-cycle present."""
    n = len(P); off = ~np.eye(n, dtype=bool)
    strict = (P > .5) & off
    cond = bool(np.any(np.all(strict | ~off, axis=1)))
    S1 = strict.astype(int)
    cycle = bool(np.trace(S1 @ S1 @ S1) > 0)
    return {'condorcet_winner': cond, 'majority_cycle': cycle}


def digraph_flags(n, src, dst):
    """Strict-majority digraph (ties already dropped): any directed cycle (an SCC
    of size > 1) and whether a top set (SCC with no incoming edge from outside)
    itself cycles."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if len(src) == 0:
        return {'any_cycle': False, 'top_cycle': False}
    g = coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n)).tocsr()
    k, lab = connected_components(g, directed=True, connection='strong')
    size = np.bincount(lab, minlength=k)
    incoming = np.zeros(k, bool)
    for a, b in zip(src, dst):
        if lab[a] != lab[b]: incoming[lab[b]] = True
    return {'any_cycle': bool(np.any(size > 1)), 'top_cycle': bool(np.any((size > 1) & ~incoming))}


def winner_status(P):
    n = len(P); off = ~np.eye(n, dtype=bool)
    if np.any(np.all((P > .5) | ~off, axis=1)): return 'strict'
    if np.any(np.all((P >= .5) | ~off, axis=1)): return 'weak_only'
    return 'none'


def matrix_flags(P, tol=0.):
    """q0039 classification of a complete matrix: winner status and cycle presence."""
    Q = np.where(np.abs(P - .5) <= tol, .5, P)
    n = len(Q); i, j = np.nonzero((Q > .5) & ~np.eye(n, dtype=bool))
    return {'winner_status': winner_status(Q), **digraph_flags(n, i, j)}


def matrix_stats(P):
    """Complete matrix: Condorcet winner, majority cycle, Borda vs maximal lottery."""
    n = len(P)
    off = ~np.eye(n, dtype=bool)
    condorcet = bool(np.any(np.all((P > .5) | ~off, axis=1)))
    weak = bool(np.any(np.all((P >= .5) | ~off, axis=1)))
    strict = (P > .5) & off
    cycle = False
    for i in range(n):
        for j in range(n):
            if strict[i, j]:
                for k in range(n):
                    if strict[j, k] and strict[k, i]:
                        cycle = True; break
            if cycle: break
        if cycle: break
    borda = (P * off).sum(axis=1) / (n - 1)
    winners = np.flatnonzero(np.isclose(borda, borda.max(), atol=1e-12))
    ml = maximal_lottery(P)
    support = ml > 1e-9
    bpol = np.zeros(n); bpol[winners] = 1. / len(winners)
    flags = matrix_flags(P)
    return {'condorcet_winner': condorcet, 'weak_condorcet_winner': weak, 'majority_cycle': cycle,
            'winner_status': flags['winner_status'], 'any_cycle': flags['any_cycle'], 'top_cycle': flags['top_cycle'],
            'borda_outside_ml_support': bool(not np.any(support[winners])),
            'l1_borda_ml': float(np.abs(bpol - ml).sum()), 'ml_support_size': int(support.sum()),
            'borda_tie': len(winners) > 1}


def triangle_cyclic(graph, phat):
    """Share of graph triangles whose strict majority directions form a cycle."""
    t = graph.triangles
    if len(t) == 0:
        return np.full(np.shape(phat)[:-1], np.nan)
    a, b, c = phat[..., t[:, 0]], phat[..., t[:, 1]], phat[..., t[:, 2]]
    # Triangle edges are (i,j), (j,k), (i,k) with i<j<k.
    cyc = ((a > .5) & (b > .5) & (c < .5)) | ((a < .5) & (b < .5) & (c > .5))
    return cyc.mean(axis=-1)


def largest_clique(graph):
    g = nx.Graph(); g.add_nodes_from(range(len(graph.models)))
    g.add_edges_from(map(tuple, graph.edges))
    cliques = (sorted(c) for c in nx.find_cliques(g))
    return min(cliques, key=lambda c: (-len(c), c), default=[])


def clique_matrix(graph, phat, clique):
    pos = {tuple(e): k for k, e in enumerate(graph.edges)}
    n = len(clique); P = np.full((n, n), .5)
    for x in range(n):
        for z in range(x + 1, n):
            v = phat[pos[clique[x], clique[z]]]
            P[x, z] = v; P[z, x] = 1 - v
    return P


def decision(graph, counts, rng, null=200):
    """Observed decision statistics and their means under the BT null with the
    same per-edge vote counts and feasible empirical tie rates."""
    total = counts.sum(axis=1)
    phat = (counts[:, 0] + .5 * counts[:, 1]) / total
    p_bt, _, _ = graph.fit(counts)
    draws = categorical(total, p_bt, counts[:, 1] / total, rng, null)
    dphat = (draws[..., 0] + .5 * draws[..., 1]) / total
    out = {'triangles': int(len(graph.triangles)),
           'intransitive_triad_share': float(triangle_cyclic(graph, phat)),
           'intransitive_triad_share_null': float(np.nanmean(triangle_cyclic(graph, dphat)))}
    out['intransitive_triad_excess'] = out['intransitive_triad_share'] - out['intransitive_triad_share_null']
    clique = largest_clique(graph)
    out['clique_size'] = len(clique)
    out['clique_items'] = [graph.models[k] for k in clique]
    if len(clique) >= 3:
        obs = matrix_stats(clique_matrix(graph, phat, clique))
        nul = [matrix_stats(clique_matrix(graph, d, clique)) for d in dphat]
        for key in ['condorcet_winner', 'majority_cycle', 'borda_outside_ml_support', 'l1_borda_ml',
                    'ml_support_size']:
            out[key] = obs[key]
            out[key + '_null_mean'] = float(np.mean([r[key] for r in nul]))
        out['no_condorcet_null_prob'] = 1 - out['condorcet_winner_null_mean']
    return out

# ------------------------------------------------------------ partitions

def bt_identifiable(n, local, counts):
    """Finite BT MLE exists iff each connected component of the win graph is
    strongly connected (ties count as half a win in both directions)."""
    g = nx.DiGraph(); g.add_nodes_from(range(n))
    for (i, j), c in zip(local, counts):
        if c[0] + c[1] > 0: g.add_edge(int(i), int(j))
        if c[2] + c[1] > 0: g.add_edge(int(j), int(i))
    return all(nx.is_strongly_connected(g.subgraph(comp)) for comp in nx.weakly_connected_components(g))


def build_groups(edges, items, group_counts, min_votes, labels):
    """Per group: the graph of edges with >= min_votes group votes. Supported if
    >= 3 items and >= 1 triangle (n10's rule)."""
    support, groups = [], []
    for g, label in enumerate(labels):
        tot = group_counts[g].sum(axis=1)
        sel = np.flatnonzero(tot >= min_votes)
        nodes = np.unique(edges[sel]) if len(sel) else np.array([], int)
        row = {'group': label, 'votes_all_edges': int(tot.sum()), 'edges': int(len(sel)),
               'items': int(len(nodes)), 'triangles': 0, 'supported': False}
        if len(nodes) >= 3:
            local = np.searchsorted(nodes, edges[sel])
            graph = Graph.build([items[k] for k in nodes], local, tot[sel])
            row['triangles'] = int(len(graph.triangles))
            row['bt_identifiable'] = bt_identifiable(len(nodes), local, group_counts[g][sel])
            if len(graph.triangles) and row['bt_identifiable']:
                row['supported'] = True
                groups.append({'index': g, 'label': label, 'sel': sel, 'graph': graph})
        row['selected_votes'] = int(tot[sel].sum())
        support.append(row)
    return support, groups


CTX = {}


def _init(ctx):
    CTX.clear(); CTX.update(ctx)


def _boot(seed):
    c = CTX; rng = np.random.default_rng(seed)
    w = rng.poisson(1., c['n_clusters'])[c['cluster']].astype(float)
    E = c['E']; G = c['G']
    gc = tally(c['gcode'], w[c['grows']], G * E * 3).reshape(G, E, 3).astype(int)
    pc = tally(c['pcode'], w, E * 3).reshape(E, 3).astype(int)
    gains, weights, skipped = [], [], 0
    for grp in c['groups']:
        group = gc[grp['index']][grp['sel']]; pool = pc[grp['sel']]
        if np.any(group.sum(axis=1) == 0):
            skipped += 1; continue
        try:
            r = contrast(grp['graph'], group, pool, rng, c['null'], c['matched'])
        except RuntimeError:
            skipped += 1; continue
        gains.append(r['heterogeneity_gain']); weights.append(group.sum())
    if not gains:
        return {'gain': np.nan, 'skipped': skipped}
    return {'gain': float(np.average(gains, weights=weights)), 'group_gains': gains, 'skipped': skipped}


def point_gain(edges, items, group_counts, pool_counts, min_votes, labels, rng, null, matched):
    """n10 heterogeneity gain for one labelling (support rule re-applied)."""
    _, groups = build_groups(edges, items, group_counts, min_votes, labels)
    gains, weights = [], []
    for grp in groups:
        group = group_counts[grp['index']][grp['sel']].astype(int); pool = pool_counts[grp['sel']].astype(int)
        try:
            r = contrast(grp['graph'], group, pool, rng, null, matched)
        except RuntimeError:
            continue
        gains.append(r['heterogeneity_gain']); weights.append(group.sum())
    if len(gains) < 1:
        return np.nan, 0
    return float(np.average(gains, weights=weights)), len(gains)


def _perm(seed):
    """Random split: permute group labels across rating blocks (within strata),
    keeping each block's votes together, so rater-level coupling is preserved."""
    c = CTX; rng = np.random.default_rng(seed)
    nb = len(c['block_label'])
    shuf = np.lexsort((rng.random(nb), c['block_stratum']))
    new = np.empty(nb, int); new[c['block_sorted']] = c['block_label'][shuf]
    gid = new[c['row_block']]
    E = c['E']; G = c['G']
    gcode = gid * E * 3 + c['pcode'][c['grows']]
    gc = tally(gcode, np.ones(len(gcode)), G * E * 3).reshape(G, E, 3)
    gain, ng = point_gain(c['edges'], c['items'], gc, c['pool_counts'], c['min_votes'], c['labels'], rng,
                          c['null'], c['matched'])
    return {'gain': gain, 'supported': ng}


def partition_analysis(df, partition, min_votes=50, seed=0, null=1000, matched=128, boot=1000,
                       boot_null=128, boot_matched=16, workers=1, decision_null=200, progress=None,
                       perms=0, block=None, stratum=None):
    items, edges, edge, cell = encode(df)
    E = len(edges)
    labels_all = df[partition].astype(object).where(df[partition].notna(), None).to_numpy()
    labels = sorted({x for x in labels_all if x is not None}, key=str)
    lab_idx = {x: k for k, x in enumerate(labels)}
    grows = np.flatnonzero(np.array([x is not None for x in labels_all]))
    gid = np.array([lab_idx[labels_all[r]] for r in grows], int)
    pcode = edge * 3 + cell
    gcode = gid * E * 3 + pcode[grows]
    ones = np.ones(len(df))
    pool_counts = tally(pcode, ones, E * 3).reshape(E, 3)
    group_counts = tally(gcode, ones[grows], len(labels) * E * 3).reshape(len(labels), E, 3)
    support, groups = build_groups(edges, items, group_counts, min_votes, labels)
    rng = np.random.default_rng(seed)

    # Pooled graph over all edges with >= min_votes pooled votes.
    ptot = pool_counts.sum(axis=1); psel = np.flatnonzero(ptot >= min_votes)
    pnodes = np.unique(edges[psel])
    pooled = {'items': int(len(pnodes)), 'edges': int(len(psel)), 'votes': int(ptot[psel].sum())}
    if len(pnodes) >= 3:
        pg = Graph.build([items[k] for k in pnodes], np.searchsorted(pnodes, edges[psel]), ptot[psel])
        from sim.r2.graph import graph_summary
        pooled['bt_identifiable'] = bt_identifiable(len(pnodes), np.searchsorted(pnodes, edges[psel]), pool_counts[psel])
        try:
            s = graph_summary(pg, pool_counts[psel].astype(int), rng, null=null, full=True)
            pooled.update({k: v for k, v in s.items() if not isinstance(v, np.ndarray)})
        except RuntimeError as err:
            pooled['summary_error'] = str(err)
        if len(pg.triangles):
            try:
                pooled.update(decision(pg, pool_counts[psel].astype(int), rng, decision_null))
            except RuntimeError as err:
                pooled['decision_error'] = str(err)

    rows = []
    for k, grp in enumerate(groups):
        group = group_counts[grp['index']][grp['sel']].astype(int)
        pool = pool_counts[grp['sel']].astype(int)
        r = contrast(grp['graph'], group, pool, rng, null, matched, full=True)
        d = decision(grp['graph'], group, rng, decision_null)
        row = {'group': grp['label'], 'items': len(grp['graph'].models), 'edges': len(grp['sel']),
               'triangles': len(grp['graph'].triangles), 'votes': int(group.sum()),
               'heterogeneity_gain': r['heterogeneity_gain']}
        for key, v in r['group'].items():
            if not isinstance(v, np.ndarray): row['group_' + key] = v
        for key, v in r['pooled_matched'].items():
            if not isinstance(v, np.ndarray): row['pooled_' + key] = v
        for key, v in d.items(): row['decision_' + key] = v
        rows.append(row)
        if progress: progress(.1 + .2 * (k + 1) / max(len(groups), 1), {'groups_done': k + 1})
    result = {'items': items, 'n_votes': int(len(df)), 'n_edges_observed': int(E),
              'partition': partition, 'min_votes': min_votes, 'support': support,
              'groups': rows, 'pooled': pooled, 'supported_groups': len(groups),
              'labels': [str(x) for x in labels]}
    if not groups:
        return result
    wts = np.array([r['votes'] for r in rows], float)
    gain = float(np.average([r['heterogeneity_gain'] for r in rows], weights=wts))
    result['heterogeneity_gain'] = gain
    result['group_kappa_excess_mean'] = float(np.average([r['group_kappa_excess'] for r in rows], weights=wts))
    result['pooled_matched_kappa_excess_mean'] = float(np.average([r['pooled_kappa_excess'] for r in rows], weights=wts))
    result['group_kappa_mean'] = float(np.average([r['group_kappa'] for r in rows], weights=wts))
    result['pooled_matched_kappa_mean'] = float(np.average([r['pooled_kappa'] for r in rows], weights=wts))
    for key in ['intransitive_triad_share', 'intransitive_triad_excess']:
        result['group_' + key + '_mean'] = float(np.average([r['decision_' + key] for r in rows], weights=wts))

    # Cluster (Poisson) bootstrap: fixed graphs and Hodge weights; the BT nulls
    # are refit and the pool rematched in every replicate.
    if boot > 0:
        ccode, clusters = pd.factorize(df['cluster'], use_na_sentinel=False)
        ctx = {'n_clusters': len(clusters), 'cluster': ccode, 'E': E, 'G': len(labels),
               'gcode': gcode, 'grows': grows, 'pcode': pcode,
               'groups': groups, 'null': boot_null, 'matched': boot_matched}
        seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence([seed, 18]).spawn(boot)]
        samples = []
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(ctx,)) as ex:
                for start in range(0, boot, 4 * workers):
                    samples.extend(ex.map(_boot, seeds[start:start + 4 * workers]))
                    if progress: progress(.3 + .65 * len(samples) / boot, {'bootstrap_done': len(samples)})
        else:
            _init(ctx); samples = [_boot(s) for s in seeds]
        draws = np.array([s['gain'] for s in samples], float)
        draws = draws[np.isfinite(draws)]
        centered = draws - draws.mean()
        lo, hi = gain + np.quantile(centered, [.025, .975])
        se = float(draws.std(ddof=1))
        prior = .25 ** 2
        post_var = 1 / (1 / prior + 1 / se ** 2); post_mean = post_var * gain / se ** 2
        result.update({'heterogeneity_gain_ci_low': float(lo), 'heterogeneity_gain_ci_high': float(hi),
                       'bootstrap_standard_error': se, 'bootstrap_replicates': int(len(draws)),
                       'bootstrap_mean_gain': float(draws.mean()),
                       'bootstrap_group_skips': int(sum(s['skipped'] for s in samples)),
                       'posterior_positive_normal_approx': float(ndtr(post_mean / np.sqrt(post_var))),
                       'bootstrap_draws': draws.tolist()})

    # Random-split null: same pipeline on labels permuted across rating blocks.
    if perms > 0:
        bcode, _ = pd.factorize(df[block].astype(object).to_numpy()[grows], use_na_sentinel=False)
        nb = int(bcode.max()) + 1
        block_label = np.full(nb, -1); block_label[bcode] = gid
        if np.any(block_label[bcode] != gid):
            raise ValueError('Group label is not constant within a permutation block')
        if stratum is None:
            block_stratum = np.zeros(nb, int)
        else:
            scode, _ = pd.factorize(df[stratum].astype(object).to_numpy()[grows], use_na_sentinel=False)
            block_stratum = np.zeros(nb, int); block_stratum[bcode] = scode
        ctx = {'block_label': block_label, 'block_stratum': block_stratum,
               'block_sorted': np.argsort(block_stratum, kind='stable'), 'row_block': bcode,
               'E': E, 'G': len(labels), 'pcode': pcode, 'grows': grows, 'edges': edges, 'items': items,
               'pool_counts': pool_counts, 'min_votes': min_votes, 'labels': labels,
               'null': boot_null, 'matched': boot_matched}
        seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence([seed, 99]).spawn(perms)]
        out = []
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(ctx,)) as ex:
                for start in range(0, perms, 4 * workers):
                    out.extend(ex.map(_perm, seeds[start:start + 4 * workers]))
                    if progress: progress(.95 + .05 * len(out) / perms, {'permutations_done': len(out)})
        else:
            _init(ctx); out = [_perm(s) for s in seeds]
        pg = np.array([o['gain'] for o in out], float); pg = pg[np.isfinite(pg)]
        # The observed gain recomputed with the permutation-sized null/matched reps, for a like-for-like rank.
        obs_small, _ = point_gain(edges, items, group_counts, pool_counts, min_votes, labels,
                                  np.random.default_rng([seed, 7]), boot_null, boot_matched)
        result.update({'random_split_permutations': int(len(pg)), 'random_split_blocks': nb,
                       'random_split_gain_mean': float(pg.mean()), 'random_split_gain_sd': float(pg.std(ddof=1)),
                       'random_split_gain_q025': float(np.quantile(pg, .025)),
                       'random_split_gain_q975': float(np.quantile(pg, .975)),
                       'random_split_supported_groups_mean': float(np.mean([o['supported'] for o in out])),
                       'heterogeneity_gain_vs_random': gain - float(pg.mean()),
                       'random_split_p_value': float((1 + np.sum(pg >= obs_small)) / (1 + len(pg))),
                       'random_split_draws': pg.tolist(),
                       'random_split_block': block, 'random_split_stratum': stratum})
        if 'bootstrap_standard_error' in result:
            se = float(np.sqrt(result['bootstrap_standard_error'] ** 2 + pg.var(ddof=1) / len(pg)))
            result['heterogeneity_gain_vs_random_ci_low'] = result['heterogeneity_gain_vs_random'] - 1.96 * se
            result['heterogeneity_gain_vs_random_ci_high'] = result['heterogeneity_gain_vs_random'] + 1.96 * se
    return result

# --------------------------------------------------- per-context matrices

def post_triangles(n, edges_local):
    nb = {k: set() for k in range(n)}
    for a, b in edges_local: nb[a].add(b); nb[b].add(a)
    out = []
    for a in range(n):
        for b in nb[a]:
            if b <= a: continue
            for c in nb[a] & nb[b]:
                if c > b: out.append((a, b, c))
    return out


def post_paired(post):
    """One context (post), items = distinct summaries, binary votes.

    For each triangle (edges ij, jk, ik), over all triples of votes (one per
    edge): cycles among triples cast by ONE worker (within) and among triples
    not all cast by one worker (mixed). If every vote were an independent draw
    from a shared P (one BT population, any P), both rates have the same
    expectation on the same triangle, so mixed - within needs no fitted null.
    Also: strict-majority cycle over all votes, and complete-matrix statistics."""
    a, b, y, w = post['a'], post['b'], post['y'], post['w']
    items = sorted(set(a) | set(b)); n = len(items); idx = {m: k for k, m in enumerate(items)}
    ia = np.array([idx[x] for x in a]); ib = np.array([idx[x] for x in b])
    swap = ia > ib; lo = np.where(swap, ib, ia); hi = np.where(swap, ia, ib); yy = np.where(swap, 1 - y, y)
    uniq, e = np.unique(lo * n + hi, return_inverse=True)
    el = np.stack([uniq // n, uniq % n], 1)
    tris = post_triangles(n, el)
    if not tris:
        return None
    pos = {(int(p), int(q)): k for k, (p, q) in enumerate(el)}
    workers, wv = np.unique(w, return_inverse=True)
    E = len(el); W = len(workers)
    N = np.zeros((W, E)); A = np.zeros((W, E))
    np.add.at(N, (wv, e), 1.); np.add.at(A, (wv, e), yy)
    Nt, At = N.sum(0), A.sum(0)
    T = np.array([[pos[t[0], t[1]], pos[t[1], t[2]], pos[t[0], t[2]]] for t in tris])
    e1, e2, e3 = T.T
    cyc_all = At[e1] * At[e2] * (Nt[e3] - At[e3]) + (Nt[e1] - At[e1]) * (Nt[e2] - At[e2]) * At[e3]
    n_all = Nt[e1] * Nt[e2] * Nt[e3]
    cyc_w = (A[:, e1] * A[:, e2] * (N[:, e3] - A[:, e3]) + (N[:, e1] - A[:, e1]) * (N[:, e2] - A[:, e2]) * A[:, e3]).sum(0)
    n_w = (N[:, e1] * N[:, e2] * N[:, e3]).sum(0)
    cyc_m = cyc_all - cyc_w; n_m = n_all - n_w
    # Within-worker triples split by labeling batch (same batch vs spanning batches).
    if 'batch' in post:
        wb, wbv = np.unique(np.char.add(np.char.add(np.asarray(w, str), '|'), np.asarray(post['batch'], str)),
                            return_inverse=True)
        Nb = np.zeros((len(wb), E)); Ab = np.zeros((len(wb), E))
        np.add.at(Nb, (wbv, e), 1.); np.add.at(Ab, (wbv, e), yy)
        cyc_s = (Ab[:, e1] * Ab[:, e2] * (Nb[:, e3] - Ab[:, e3]) + (Nb[:, e1] - Ab[:, e1]) * (Nb[:, e2] - Ab[:, e2]) * Ab[:, e3]).sum(0)
        n_s = (Nb[:, e1] * Nb[:, e2] * Nb[:, e3]).sum(0)
    else:
        cyc_s, n_s = cyc_w, n_w
    cyc_x = cyc_w - cyc_s; n_x = n_w - n_s

    def rs(c, n, mask):
        return float((c[mask] / n[mask]).sum())
    ph = At / Nt
    maj = ((ph[e1] > .5) & (ph[e2] > .5) & (ph[e3] < .5)) | ((ph[e1] < .5) & (ph[e2] < .5) & (ph[e3] > .5))
    both = (n_w > 0) & (n_m > 0)
    out = {'items': n, 'edges': E, 'votes': int(len(e)), 'workers': W, 'triangles': len(tris),
           'majority_cyclic_triangles': int(maj.sum()),
           'paired_triangles': int(both.sum()),
           'within_rate_sum': float((cyc_w[both] / n_w[both]).sum()),
           'mixed_rate_sum': float((cyc_m[both] / n_m[both]).sum()),
           'within_triangles': int((n_w > 0).sum()),
           'within_rate_sum_all': float((cyc_w[n_w > 0] / n_w[n_w > 0]).sum()),
           'mixed_triangles': int((n_m > 0).sum()),
           'mixed_rate_sum_all': float((cyc_m[n_m > 0] / n_m[n_m > 0]).sum()),
           'same_batch_triangles': int((n_s > 0).sum()), 'same_batch_rate_sum_all': rs(cyc_s, n_s, n_s > 0),
           'cross_batch_triangles': int((n_x > 0).sum()), 'cross_batch_rate_sum_all': rs(cyc_x, n_x, n_x > 0)}
    xb = (n_s > 0) & (n_x > 0)
    out.update({'xb_paired_triangles': int(xb.sum()), 'xb_same_rate_sum': rs(cyc_s, n_s, xb),
                'xb_cross_rate_sum': rs(cyc_x, n_x, xb)})
    xm = (n_x > 0) & (n_m > 0)
    out.update({'xm_paired_triangles': int(xm.sum()), 'xm_cross_rate_sum': rs(cyc_x, n_x, xm),
                'xm_mixed_rate_sum': rs(cyc_m, n_m, xm)})
    if len(pos) == n * (n - 1) // 2:
        P = np.full((n, n), .5)
        for (p, q), k in pos.items(): P[p, q] = ph[k]; P[q, p] = 1 - ph[k]
        out['complete'] = True
        out.update({'m_' + k: v for k, v in matrix_stats(P).items()})
    else:
        out['complete'] = False
    return out


def _post_job(post):
    return post_paired(post)
