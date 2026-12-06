"""n95: real-data qualifications required before READY (j0243, j0279, n93/n94 completion gate).

For each real pairwise-vote source (Arena R1, MT-Bench R4, the R7 annotator sets) and each matrix scope:
  * kappa: weighted logit-scale Hodge cyclic share (C1 convention, +0.5 smoothing, weights = votes per edge),
    pooled over matrices as sum(curl energy) / sum(energy);
  * kappa minus a BT null with binary votes (the old null) and with ternary, tie-aware votes
    (Pr(1)=p-t/2, Pr(1/2)=t, Pr(0)=1-p-t/2, t = the edge's empirical tie rate; Var = p(1-p)-t/4);
  * split-half cross-fitted curl share <curl Y_A, curl Y_B>_w / <Y_A, Y_B>_w (j0243 kcross), with halves split
    by vote (as r7070) and by rater/judge unit (removes within-rater correlated noise), each calibrated by the
    same statistic on BT-simulated votes (binary and tie-aware);
  * a cluster bootstrap over units (raters; votes when no rater id) of the unit-split cross-fitted share:
    this is a sampling interval, unlike the split-to-split SD.
Ties: "half" = half credit, "drop" = ties removed. Same per-edge vote counts everywhere.
Usage: python -m sim.n95.crossfit DATASET [--min-votes M] [--splits S] [--null R] [--boot B]
DATASET in arena, mtbench, summarize, axis, axis-criteria, multipref, prism, selftest.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(os.environ.get('LOOP_RUN_DIR', 'out_n95'))
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    with open(OUT / 'log.txt', 'a') as f:
        f.write(s + '\n')


def progress(frac, metrics=None):
    with open(OUT / 'progress.jsonl', 'a') as f:
        f.write(json.dumps({'fraction': float(frac), 'metrics': metrics or {}}) + '\n')


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x

# ------------------------------------------------------------------ loaders (a, b, y, unit, scopes)


def load_arena():
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = sorted(fs.glob('datasets/lmarena-ai/arena-human-preference-140k/data/*.parquet'))
    if not files:
        raise RuntimeError('no Arena parquet files')
    parts = []
    for f in files:
        with fs.open(f, 'rb', block_size=256 * 1024, cache_type='bytes') as fh:
            t = pq.ParquetFile(fh).read(columns=['model_a', 'model_b', 'winner']).to_pandas()
        parts.append(t)
        log('read', f.split('/')[-1], len(t))
    df = pd.concat(parts, ignore_index=True)
    df = df[df.model_a != df.model_b]
    w = df.winner.astype(str)
    # identical to r7070: anything other than model_a / model_b counts as a tie
    y = np.where(w == 'model_a', 1.0, np.where(w == 'model_b', 0.0, 0.5))
    out = pd.DataFrame({'a': df.model_a.to_numpy(), 'b': df.model_b.to_numpy(), 'y': y})
    out['unit'] = np.arange(len(out))  # no voter id in the release: units are single votes
    return out, {'all': None}, 'vote'


def load_mtbench():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'n12'))
    import mtbench_cycles as M
    df, info = M.load_mtbench('human')
    log('mtbench', json.dumps(info))
    out = pd.DataFrame({'a': df.model_a.to_numpy(), 'b': df.model_b.to_numpy(), 'y': df.ya.to_numpy(float),
                        'unit': df.judge.astype(str).to_numpy()})
    q = df.question_id.astype(int).to_numpy(); t = df.turn.astype(int).to_numpy()
    out['question'] = [f'{a}|{b}' for a, b in zip(q, t)]
    out['category'] = [M.category(a) for a in q]
    return out, {'all': None, 'category': 'category', 'question': 'question'}, 'judge'


def load_r7(dataset, partition, unit_cols, scopes=None):
    from sim.r7 import experiment as E
    df = E.load(dataset, partition)
    unit = df[unit_cols[0]].astype(str)
    for c in unit_cols[1:]:
        unit = unit + '|' + df[c].astype(str)
    out = pd.DataFrame({'a': df.a.astype(str).to_numpy(), 'b': df.b.astype(str).to_numpy(),
                        'y': df.y.to_numpy(float), 'unit': unit.to_numpy()})
    sc = {'all': None}
    for s in scopes or []:
        out[s] = df[s].astype(str).to_numpy()
        sc[s] = s
    return out, sc, '+'.join(unit_cols)


LOADERS = {
    'arena': load_arena,
    'mtbench': load_mtbench,
    'summarize': lambda: load_r7('summarize', 'worker', ['worker']),
    'axis': lambda: load_r7('axis', 'worker', ['worker']),
    'axis-criteria': lambda: load_r7('axis', 'criterion', ['worker'], ['criterion']),
    'multipref': lambda: load_r7('multipref', 'pool', ['evaluator']),
    'prism': lambda: load_r7('prism', 'region', ['user']),
}

# ------------------------------------------------------------------ statistics


def bt_fit(W, ridge=1e-6, iters=200):
    n = W.shape[0]; N = W + W.T; s = np.zeros(n)
    for _ in range(iters):
        S = 1 / (1 + np.exp(-(s[:, None] - s[None, :])))
        g = (W - N * S).sum(1) - ridge * s
        Hm = N * S * (1 - S)
        H = np.diag(Hm.sum(1)) - Hm + ridge * np.eye(n)
        step = np.linalg.lstsq(H, g, rcond=None)[0]
        s = s + step; s -= s.mean()
        if np.abs(step).max() < 1e-10:
            break
    return s


class Matrix:
    """One comparison matrix: local items, edges (lo < hi), per-vote edge index and outcome for lo."""

    def __init__(self, a, b, y, unit, min_votes):
        items = np.array(sorted(set(a) | set(b)), dtype=object)
        idx = {m: k for k, m in enumerate(items)}
        ia = np.array([idx[x] for x in a]); ib = np.array([idx[x] for x in b])
        lo, hi = np.minimum(ia, ib), np.maximum(ia, ib)
        yl = np.where(ia < ib, y, 1 - y)
        n = len(items)
        code = lo * n + hi
        uc, inv, cnt = np.unique(code, return_inverse=True, return_counts=True)
        keep_e = cnt >= min_votes
        keep_v = keep_e[inv]
        uc = uc[keep_e]
        remap = -np.ones(len(keep_e), int); remap[keep_e] = np.arange(keep_e.sum())
        self.edge = remap[inv[keep_v]]
        self.y = yl[keep_v]; self.unit = unit[keep_v]
        used = np.unique(np.concatenate([uc // n, uc % n])) if len(uc) else np.array([], int)
        rm = -np.ones(n, int); rm[used] = np.arange(len(used))
        self.i, self.j = rm[uc // n], rm[uc % n]
        self.n, self.E = len(used), len(uc)
        self.items = list(items[used])
        self.B = np.zeros((self.E, self.n))
        if self.E:
            self.B[np.arange(self.E), self.i] = 1; self.B[np.arange(self.E), self.j] = -1

    def tallies(self, y, weight=None):
        w = np.ones(len(y)) if weight is None else weight
        return (np.bincount(self.edge, weights=w * y, minlength=self.E),
                np.bincount(self.edge, weights=w, minlength=self.E))

    def resid(self, wins, tot, w, m):
        Y = np.log((wins[m] + .5) / (tot[m] - wins[m] + .5))
        B = self.B[m]; sw = np.sqrt(w)
        s = np.linalg.lstsq(B * sw[:, None], Y * sw, rcond=None)[0]
        return Y, Y - B @ s

    def energies(self, wins, tot):
        m = tot > 0
        if m.sum() < 3:
            return 0., 0.
        w = tot[m]
        Y, r = self.resid(wins, tot, w, m)
        return float((w * r * r).sum()), float((w * Y * Y).sum())

    def cross(self, wA, tA, wB, tB):
        m = (tA > 0) & (tB > 0)
        if m.sum() < 3:
            return 0., 0.
        w = (tA + tB)[m]
        YA, rA = self.resid(wA, tA, w, m)
        YB, rB = self.resid(wB, tB, w, m)
        return float((w * rA * rB).sum()), float((w * YA * YB).sum())

    def bt_probs(self, y):
        wins, tot = self.tallies(y)
        W = np.zeros((self.n, self.n))
        W[self.i, self.j] = wins; W[self.j, self.i] = tot - wins
        s = bt_fit(W)
        p = 1 / (1 + np.exp(-(s[self.i] - s[self.j])))
        return p

    def tie_rate(self, y):
        ties, tot = self.tallies((y == .5).astype(float))
        return np.divide(ties, tot, out=np.zeros_like(ties), where=tot > 0)


def simulate(mat, p_edge, t_edge, rng, ternary):
    p = p_edge[mat.edge]
    u = rng.random(len(p))
    if not ternary:
        return (u < p).astype(float)
    t = np.minimum(t_edge[mat.edge], 2 * np.minimum(p, 1 - p))
    return np.where(u < p - t / 2, 1.0, np.where(u < p + t / 2, 0.5, 0.0))


def split_weights(mat, rng, by_unit, ucodes=None):
    if not by_unit:
        m = rng.random(len(mat.y)) < .5
    else:
        side = rng.random(ucodes.max() + 1) < .5
        m = side[ucodes]
    return m.astype(float), (~m).astype(float)


def analyse_scope(mats, args, rng, has_units):
    """mats: list of Matrix (one per scope value), each with its own ties already applied."""
    res = {}
    for mat in mats:
        mat.ucode = np.unique(mat.unit, return_inverse=True)[1] if mat.E else np.zeros(0, int)
    # observed kappa
    num = den = 0.
    for mat in mats:
        a, b = mat.energies(*mat.tallies(mat.y)); num += a; den += b
    res['kappa'] = num / den if den > 0 else np.nan
    res['matrices'] = int(sum(m.E >= 3 for m in mats))
    res['votes'] = int(sum(len(m.y) for m in mats))
    res['edges'] = int(sum(m.E for m in mats))
    res['tie_share'] = float(sum((m.y == .5).sum() for m in mats) / max(res['votes'], 1))
    fits = [(m.bt_probs(m.y) if m.E else np.zeros(0), m.tie_rate(m.y) if m.E else np.zeros(0)) for m in mats]
    variants = [('binary', False)] + ([('ternary', True)] if res['tie_share'] > 0 else [])
    # kappa nulls
    for name, tern in variants:
        vals = []
        for _ in range(args.null):
            num = den = 0.
            for m, (p, t) in zip(mats, fits):
                if m.E < 3:
                    continue
                a, b = m.energies(*m.tallies(simulate(m, p, t, rng, tern))); num += a; den += b
            vals.append(num / den if den > 0 else np.nan)
        vals = np.array(vals)
        res[f'kappa_null_{name}'] = float(np.nanmean(vals)); res[f'kappa_null_{name}_sd'] = float(np.nanstd(vals))
        res[f'kappa_excess_{name}'] = res['kappa'] - res[f'kappa_null_{name}']
    # cross-fitted shares
    modes = [('vote', False)] + ([('unit', True)] if has_units else [])
    for mode, by_unit in modes:
        def cross_of(ys):
            nums, dens = 0., 0.
            for m, y in zip(mats, ys):
                if m.E < 3:
                    continue
                wa, wb = split_weights(m, rng, by_unit, m.ucode)
                a, b = m.cross(*m.tallies(y, wa), *m.tallies(y, wb)); nums += a; dens += b
            return nums, dens
        obs = np.array([cross_of([m.y for m in mats]) for _ in range(args.splits)])
        res[f'cross_{mode}'] = float(obs[:, 0].sum() / obs[:, 1].sum())
        with np.errstate(invalid='ignore', divide='ignore'):
            res[f'cross_{mode}_split_sd'] = float(np.nanstd(obs[:, 0] / obs[:, 1]))
        for name, tern in variants:
            nl = np.array([cross_of([simulate(m, p, t, rng, tern) if m.E else m.y for m, (p, t) in zip(mats, fits)])
                           for _ in range(args.splits)])
            res[f'cross_{mode}_null_{name}'] = float(nl[:, 0].sum() / nl[:, 1].sum())
            with np.errstate(invalid='ignore', divide='ignore'):
                res[f'cross_{mode}_null_{name}_sd'] = float(np.nanstd(nl[:, 0] / nl[:, 1]))
            res[f'cross_{mode}_excess_{name}'] = res[f'cross_{mode}'] - res[f'cross_{mode}_null_{name}']
    # cluster bootstrap of the unit-split (or vote-split) share: resample units with replacement,
    # each copy of a unit goes wholly to one half
    if args.boot:
        allu = np.unique(np.concatenate([m.unit for m in mats if m.E] or [np.zeros(0)]))
        uidx = {u: k for k, u in enumerate(allu)}
        gcodes = [np.array([uidx[u] for u in m.unit], int) for m in mats]
        bs = []
        for _ in range(args.boot):
            mult = rng.multinomial(len(allu), np.full(len(allu), 1 / len(allu)))
            # every copy of a resampled unit goes to the same half: splitting copies across halves would
            # put the same votes in both halves and bring back the noise energy (n95 bug, r12591-r12602)
            side = rng.random(len(allu)) < .5
            cA = mult * side; cB = mult * (~side)
            nums = dens = 0.
            for m, g in zip(mats, gcodes):
                if m.E < 3:
                    continue
                a, b = m.cross(*m.tallies(m.y, cA[g].astype(float)), *m.tallies(m.y, cB[g].astype(float)))
                nums += a; dens += b
            bs.append(nums / dens if dens > 0 else np.nan)
        bs = np.array(bs)
        res['cross_boot_unit'] = 'vote' if not has_units else 'rater'
        res['cross_boot_split'] = 'whole-unit'
        res['cross_boot_mean'] = float(np.nanmean(bs)); res['cross_boot_se'] = float(np.nanstd(bs))
        res['cross_boot_q025'], res['cross_boot_q975'] = map(float, np.nanquantile(bs, [.025, .975]))
        res['cross_boot_prob_positive'] = float(np.nanmean(bs > 0))
    return res


def build(df, scope_col, ties, min_votes):
    # edges are selected on all votes (ties included, as r7070), then ties are dropped for "drop"
    pair = np.where(df.a.astype(str) < df.b.astype(str), df.a.astype(str) + '\t' + df.b.astype(str),
                    df.b.astype(str) + '\t' + df.a.astype(str))
    sc = np.full(len(df), 'all', dtype=object) if scope_col is None else df[scope_col].astype(str).to_numpy(object)
    key = pd.Series(sc + '\n' + pair)
    keep = (key.map(key.value_counts()) >= min_votes).to_numpy()
    d = df[keep]
    if ties == 'drop':
        d = d[d.y != .5]
    groups = [('all', d)] if scope_col is None else list(d.groupby(scope_col, sort=True))
    mats = []
    for _, g in groups:
        mats.append(Matrix(g.a.to_numpy(object), g.b.to_numpy(object), g.y.to_numpy(float),
                           g.unit.to_numpy(object), 1))
    return mats

# ------------------------------------------------------------------ known-answer control (j0279)


def selftest(args, rng):
    """Three items, three edges, all p = 1/2, ties t = 1/2, N votes per edge. Expected weighted logit curl
    energy: ternary/binary -> 1/2 as N grows (j0279 derivation). Also: BT-generated data give cross ~ null."""
    N = 400; R = 3000
    edges = [(0, 1), (1, 2), (0, 2)]
    a = np.repeat([e[0] for e in edges], N).astype(object); b = np.repeat([e[1] for e in edges], N).astype(object)
    y0 = np.full(len(a), .5)
    m = Matrix(a, b, y0, np.arange(len(a)).astype(object), 1)
    p = np.full(3, .5); t = np.full(3, .5)
    eb = np.mean([m.energies(*m.tallies(simulate(m, p, t, rng, False)))[0] for _ in range(R)])
    et = np.mean([m.energies(*m.tallies(simulate(m, p, t, rng, True)))[0] for _ in range(R)])
    ratio = et / eb
    # BT truth on 6 items, ternary votes: cross-fitted share should be ~0 (noise cancels)
    s = np.linspace(-1, 1, 6); pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    a = np.repeat([q[0] for q in pairs], 60).astype(object); b = np.repeat([q[1] for q in pairs], 60).astype(object)
    pe = np.array([1 / (1 + np.exp(-(s[i] - s[j]))) for i, j in pairs])
    m2 = Matrix(a, b, np.zeros(len(a)), np.arange(len(a)).astype(object), 1)
    y = simulate(m2, pe, np.full(len(pairs), .3), rng, True)
    m2.y = y
    m2.ucode = np.arange(len(y))
    cr = []
    for _ in range(200):
        wa, wb = split_weights(m2, rng, False)
        cr.append(m2.cross(*m2.tallies(y, wa), *m2.tallies(y, wb)))
    cr = np.array(cr)
    return {'selftest_curl_energy_ratio_ternary_binary': float(ratio),
            'selftest_curl_energy_binary': float(eb), 'selftest_curl_energy_ternary': float(et),
            'selftest_bt_cross_share': float(cr[:, 0].sum() / cr[:, 1].sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=sorted(LOADERS) + ['selftest'])
    ap.add_argument('--min-votes', type=int, default=1)
    ap.add_argument('--splits', type=int, default=100)
    ap.add_argument('--null', type=int, default=200)
    ap.add_argument('--boot', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--scopes', default='')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    progress(0., {'stage': 'start'})
    st = selftest(args, rng)
    log('selftest', json.dumps(st))
    # gate on the exact j0279 control only; the BT cross share is one finite dataset (reported, not gated)
    ok_self = abs(st['selftest_curl_energy_ratio_ternary_binary'] - .5) < .08
    if args.dataset == 'selftest':
        (OUT / 'result.json').write_text(json.dumps({'metrics': clean(st), 'state': {}, 'cost': 0., 'tracking_url': ''}))
        sys.exit(0 if ok_self else 1)
    if not ok_self:
        log('SELFTEST FAILED'); sys.exit(1)
    df, scopes, unit_name = LOADERS[args.dataset]()
    if len(df) == 0:
        log('no data'); sys.exit(1)
    if args.scopes:
        scopes = {k: v for k, v in scopes.items() if k in args.scopes.split(',')}
    has_units = unit_name != 'vote'
    log(args.dataset, 'votes', len(df), 'units', df.unit.nunique(), 'tie share', float((df.y == .5).mean()))
    rows, summary = [], {}
    jobs = [(s, c, t) for s, c in scopes.items() for t in ('half', 'drop')]
    for k, (scope, col, ties) in enumerate(jobs):
        if ties == 'drop' and (df.y == .5).sum() == 0:
            continue
        mats = build(df, col, ties, args.min_votes)
        r = analyse_scope(mats, args, rng, has_units)
        r.update(dataset=args.dataset, scope=scope, ties=ties, unit=unit_name, min_votes=args.min_votes)
        if scope == 'all' and len(mats) == 1:
            r['items'] = len(mats[0].items)
        rows.append(r); summary[f'{scope}_{ties}'] = r
        log(scope, ties, json.dumps(clean(r)))
        progress((k + 1) / len(jobs), {f'{scope}_{ties}_kappa': r['kappa'], f'{scope}_{ties}_cross_vote': r['cross_vote']})
    d = OUT / 'results' / 'n95'
    d.mkdir(parents=True, exist_ok=True)
    tag = f'{args.dataset}-m{args.min_votes}'
    pd.DataFrame([clean(r) for r in rows]).to_csv(d / f'crossfit-{tag}.csv', index=False)
    (d / f'crossfit-{tag}.json').write_text(json.dumps(clean({'rows': rows, 'selftest': st, 'args': vars(args)}), indent=1))
    a = summary.get('all_half') or rows[0]
    metrics = {'dataset': args.dataset, 'votes': a['votes'], 'edges': a['edges'], 'tie_share': a['tie_share'],
               'kappa_half': a['kappa'], 'kappa_excess_binary_half': a.get('kappa_excess_binary'),
               'kappa_excess_ternary_half': a.get('kappa_excess_ternary'),
               'cross_vote_half': a.get('cross_vote'), 'cross_vote_excess_binary_half': a.get('cross_vote_excess_binary'),
               'cross_vote_excess_ternary_half': a.get('cross_vote_excess_ternary'),
               'cross_unit_half': a.get('cross_unit'), 'cross_unit_excess_ternary_half': a.get('cross_unit_excess_ternary'),
               'cross_boot_se_half': a.get('cross_boot_se'), 'cross_boot_q025_half': a.get('cross_boot_q025'),
               'cross_boot_q975_half': a.get('cross_boot_q975'), 'scopes_done': len(rows), **st}
    dd = summary.get('all_drop')
    if dd:
        metrics.update(kappa_drop=dd['kappa'], kappa_excess_binary_drop=dd['kappa_excess_binary'],
                       cross_vote_drop=dd['cross_vote'], cross_vote_excess_binary_drop=dd['cross_vote_excess_binary'],
                       cross_unit_drop=dd.get('cross_unit'), cross_boot_q025_drop=dd.get('cross_boot_q025'),
                       cross_boot_q975_drop=dd.get('cross_boot_q975'))
    state = {'cyclic_share_kappa': a['kappa']}
    (OUT / 'result.json').write_text(json.dumps({'metrics': clean(metrics), 'state': clean(state),
                                                 'cost': 0., 'tracking_url': '',
                                                 'seconds': time.time() - T0}, indent=1))
    progress(1., {'kappa_half': a['kappa']})
    log('METRICS', json.dumps(clean(metrics)))


if __name__ == '__main__':
    main()
