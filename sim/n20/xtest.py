"""n20: one frozen, tie-aware test of intransitivity per human dataset (authors' ruling 00:30, item 3a).

Frozen statistic T (j0243's split-half cross-fitted curl share, n95 conventions):
  Y_e = log((wins_e + .5) / (N_e - wins_e + .5)), wins = half-credit wins (tie = 1/2), weights w_e = votes on edge e.
  T = sum_s sum_m <curl Y_A, curl Y_B>_w / sum_s sum_m <Y_A, Y_B>_w  over S = 32 random halvings.
  Each halving puts every split unit (the rater where the data name raters, else the vote) wholly in one half
  (q0058: copies of a resampled unit never straddle halves); w = N_A + N_B on edges seen in both halves;
  "curl Y" is the residual of the w-weighted least-squares gradient fit; matrices with < 3 such edges are skipped.
Null (primary): parametric bootstrap from the scope's fitted Bradley-Terry-Davidson model (strengths per item,
  one tie parameter nu per matrix, joint MLE, so the expected tie count of each matrix equals the observed).
  Each replicate draws the design by a two-way cluster bootstrap (whole prompts and whole raters with replacement,
  vote multiplicity = product of the two multiplicities: same pairs, same expected count per pair), draws a fresh
  outcome for every vote copy from the fitted model, and recomputes T exactly as for the data.
  p = (1 + #{T_null >= T_obs}) / (1 + R), one-sided.
Interval: worker-block (cluster) bootstrap of T on the observed outcomes, same design weights and whole-unit halving.
Variants (secondary columns): fixed design (no design resampling), edgetie null (n95 ternary null: BT on the
  half-credit scale, per-edge empirical tie rate), drop (ties removed, binary BT null), votesplit (votes as split units).

Usage: python -m sim.n20.xtest run DATASET [--variant primary] [--null R] [--boot B] [--splits S]
       python -m sim.n20.xtest size DATASET --k K --null R        (control: rejection rate on BT-Davidson data)
       python -m sim.n20.xtest read --expect a,b,c --wait-h H      (combine every arm's file from the shared prefix)
       python -m sim.n20.xtest selftest
"""
import argparse, io, json, os, re, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(os.environ.get('LOOP_RUN_DIR', 'out_n20'))
OUT.mkdir(parents=True, exist_ok=True)
RES = OUT / 'results' / 'n20'
RES.mkdir(parents=True, exist_ok=True)
T0 = time.time()
TAG = os.environ.get('N20_TAG', 'n20-j0546')  # smoke checks use their own prefix


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    with open(OUT / 'log.txt', 'a') as f:
        f.write(s + '\n')


def progress(frac, metrics=None):
    with open(OUT / 'progress.jsonl', 'a') as f:
        f.write(json.dumps({'fraction': float(frac), 'metrics': clean(metrics or {})}) + '\n')


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [clean(v) for v in x.tolist()]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x

# ------------------------------------------------------------------ shared store (all n20 arms write one file each)


def shared_prefix():
    g = os.environ.get('LOOP_GCS_DIR', '').rstrip('/')
    if not g:
        return None
    m = re.match(r'^(.*/rloop-[0-9a-f]+)-r\d+$', g)
    base = m.group(1) if m else g.rsplit('/', 1)[0] + '/rloop'
    return f'{base}-{TAG}-shared'


def _gcs():
    from google.cloud import storage
    return storage.Client()


def _split(uri):
    b, _, p = uri[len('gs://'):].partition('/')
    return b, p


def store_put(name, text):
    pre = shared_prefix()
    if pre is None:
        log('no LOOP_GCS_DIR: shared copy skipped'); return None
    uri = f'{pre}/{name}'
    for attempt in range(5):
        try:
            if pre.startswith('gs://'):
                b, p = _split(uri)
                _gcs().bucket(b).blob(p).upload_from_string(text, content_type='application/json')
            else:
                raise RuntimeError(f'unsupported store {pre}')
            log('stored', uri); return uri
        except Exception as e:
            log('store retry', attempt, repr(e)[:300]); time.sleep(5 * (attempt + 1))
    raise RuntimeError(f'could not store {uri}')


def store_list():
    pre = shared_prefix()
    b, p = _split(pre + '/')
    return {bl.name[len(p):]: bl for bl in _gcs().list_blobs(b, prefix=p)}

# ------------------------------------------------------------------ loaders
# Each returns (df, scopes, meta). df columns: a, b, y (1 = a preferred, .5 tie, 0), unit (split unit),
# prompt / rater (resampling clusters or None), optional per-prompt item columns. scopes: name -> spec.


def _hf_parquet(glob, cols, threads=12):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from concurrent.futures import ThreadPoolExecutor
    fs = HfFileSystem()
    files = sorted(fs.glob(glob))
    if not files:
        raise RuntimeError(f'no parquet files for {glob}')

    def one(f):
        for attempt in range(5):
            try:
                with fs.open(f, 'rb', block_size=256 * 1024, cache_type='bytes') as fh:
                    return pq.ParquetFile(fh).read(columns=cols).to_pandas()
            except Exception as e:
                log('retry', f, repr(e)[:200]); time.sleep(5 * (attempt + 1))
        raise RuntimeError(f'could not read {f}')
    with ThreadPoolExecutor(threads) as ex:
        parts = list(ex.map(one, files))
    log('read', glob, 'files', len(files), 'rows', sum(len(p) for p in parts))
    return pd.concat(parts, ignore_index=True), len(files)


def load_arena():
    df, nf = _hf_parquet('datasets/lmarena-ai/arena-human-preference-140k/data/*.parquet', ['model_a', 'model_b', 'winner'], 4)
    df = df[df.model_a != df.model_b].reset_index(drop=True)
    w = df.winner.astype(str)
    y = np.where(w == 'model_a', 1.0, np.where(w == 'model_b', 0.0, 0.5))  # as r7070 / n95: anything else is a tie
    out = pd.DataFrame({'a': df.model_a.astype(str), 'b': df.model_b.astype(str), 'y': y})
    out['unit'] = np.arange(len(out)); out['prompt'] = None; out['rater'] = None  # one battle = one prompt, no voter id
    return out, {'pooled': dict(matrix=None, items=('a', 'b'), min_votes=50)}, {'files': nf, 'unit': 'vote (battle)'}


def load_mtbench():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'n12'))
    import mtbench_cycles as M
    df, info = M.load_mtbench('human')
    out = pd.DataFrame({'a': df.model_a.astype(str), 'b': df.model_b.astype(str), 'y': df.ya.to_numpy(float)})
    out['unit'] = df.judge.astype(str).to_numpy(); out['rater'] = out['unit']
    out['prompt'] = [f'{q}|{t}' for q, t in zip(df.question_id.astype(int), df.turn.astype(int))]
    return out, {'pooled': dict(matrix=None, items=('a', 'b'), min_votes=1),
                 'per_prompt': dict(matrix='prompt', items=('a', 'b'), min_votes=1)}, {**info, 'unit': 'judge'}


def load_rapidata(crit):
    cols = ['prompt', 'votes_image1', 'votes_image2', 'model1', 'model2', 'image1_path', 'image2_path']
    df, nf = _hf_parquet(f'datasets/Rapidata/human-{crit}-preferences-images/data/*.parquet', cols, 16)
    df = df[df.model1 != df.model2]
    v1 = df.votes_image1.fillna(0).astype(int).to_numpy(); v2 = df.votes_image2.fillna(0).astype(int).to_numpy()
    rows = np.r_[np.repeat(np.arange(len(df)), v1), np.repeat(np.arange(len(df)), v2)]
    y = np.r_[np.ones(v1.sum()), np.zeros(v2.sum())]
    d = df.iloc[rows]
    out = pd.DataFrame({'a': d.model1.astype(str).to_numpy(), 'b': d.model2.astype(str).to_numpy(), 'y': y,
                        'ia': d.image1_path.astype(str).to_numpy(), 'ib': d.image2_path.astype(str).to_numpy(),
                        'prompt': d.prompt.astype(str).to_numpy()})
    out['unit'] = np.arange(len(out)); out['rater'] = None  # count columns carry no rater id
    return out, {'pooled': dict(matrix=None, items=('a', 'b'), min_votes=1),
                 'per_prompt': dict(matrix='prompt', items=('a', 'b'), min_votes=1),
                 'per_prompt_image': dict(matrix='prompt', items=('ia', 'ib'), min_votes=1)}, \
        {'files': nf, 'rows': int(len(df)), 'votes': int(len(out)), 'unit': 'vote (no rater id in the count columns)'}


def load_r7(name):
    from sim.r7 import data as D
    if name == 'summarize':
        df = D.summarize_comparisons(); df = df[df.a != df.b]
        out = pd.DataFrame({'a': df.a.astype(str), 'b': df.b.astype(str), 'y': df.y.to_numpy(float),
                            'ia': df.ta.astype(str), 'ib': df.tb.astype(str), 'prompt': df.post.astype(str),
                            'unit': df.worker.astype(str)})
        sc = {'pooled': dict(matrix=None, items=('a', 'b'), min_votes=50),
              'per_prompt': dict(matrix='prompt', items=('ia', 'ib'), min_votes=1)}
        unit = 'worker'
    elif name == 'axis':
        df = D.summarize_axis_votes(); df = df[(df.criterion == 'overall') & (df.a != df.b)]
        out = pd.DataFrame({'a': df.a.astype(str), 'b': df.b.astype(str), 'y': df.y.to_numpy(float),
                            'ia': df.ta.astype(str), 'ib': df.tb.astype(str), 'prompt': df.post.astype(str),
                            'unit': df.worker.astype(str)})
        sc = {'pooled': dict(matrix=None, items=('a', 'b'), min_votes=50),
              'per_prompt': dict(matrix='prompt', items=('ia', 'ib'), min_votes=1)}
        unit = 'worker'
    elif name == 'multipref':
        df = D.multipref_votes(); df = df[(df.aspect == 'overall') & (df.a != df.b)]
        out = pd.DataFrame({'a': df.a.astype(str), 'b': df.b.astype(str), 'y': df.y.to_numpy(float),
                            'prompt': df.prompt.astype(str), 'unit': df.evaluator.astype(str)})
        sc = {'pooled': dict(matrix=None, items=('a', 'b'), min_votes=1)}
        unit = 'evaluator'
    elif name == 'prism':
        df = D.prism_votes()
        out = pd.DataFrame({'a': df.a.astype(str), 'b': df.b.astype(str), 'y': df.y.to_numpy(float),
                            'prompt': df.conversation.astype(str), 'unit': df.user.astype(str),
                            'turnkey': (df.conversation.astype(str) + '|' + df.turn.astype(str))})
        # no per-prompt scope: each conversation has one user, so whole-rater halvings never see an edge twice
        sc = {'pooled': dict(matrix=None, items=('a', 'b'), min_votes=50)}
        unit = 'user'
    else:
        raise ValueError(name)
    out = out.reset_index(drop=True)
    out['rater'] = out['unit']
    return out, sc, {'unit': unit}


LOADERS = {
    'arena': load_arena, 'mtbench': load_mtbench,
    'rapidata-style': lambda: load_rapidata('style'), 'rapidata-coherence': lambda: load_rapidata('coherence'),
    'rapidata-alignment': lambda: load_rapidata('alignment'),
    'summarize': lambda: load_r7('summarize'), 'axis': lambda: load_r7('axis'),
    'multipref': lambda: load_r7('multipref'), 'prism': lambda: load_r7('prism'),
}
DATASETS = list(LOADERS)

# ------------------------------------------------------------------ design and statistic


def sstr(x):
    """Strings with missing values as 'NA' (pandas 3 astype(str) keeps NaN)."""
    x = pd.Series(x).astype(object)
    return x.where(x.notna(), 'NA').map(str)


def codes(col):
    if col is None:
        return None, 0
    c, u = pd.factorize(sstr(col), sort=True)
    return c.astype(np.int64), len(u)


class Scope:
    """All matrices of one scope stacked block-diagonally: global items, edges (lo < hi within a matrix)."""

    def __init__(self, df, spec, unit_code, prompt_code, rater_code, drop_ties=False):
        a = sstr(df[spec['items'][0]]).to_numpy(object); b = sstr(df[spec['items'][1]]).to_numpy(object)
        y = df.y.to_numpy(float)
        mk = np.full(len(df), 'all', dtype=object) if spec['matrix'] is None else sstr(df[spec['matrix']]).to_numpy(object)
        ok = a != b
        lo = np.where(a < b, a, b); hi = np.where(a < b, b, a); yl = np.where(a < b, y, 1 - y)
        ekey = pd.Series(mk + '\x1f' + lo + '\x1f' + hi)
        cnt = ekey.map(ekey[ok].value_counts()).fillna(0).to_numpy()
        keep = ok & (cnt >= spec['min_votes'])
        if drop_ties:  # edges chosen on all votes (as n95), then ties removed
            keep &= yl != .5
        rows = np.where(keep)[0]
        if len(rows) == 0:
            raise ValueError('scope has no votes')
        while True:  # keep only matrices whose graph has a cycle (others carry no curl); one pass suffices
            ik_lo = pd.Series(mk[rows] + '\x1f' + lo[rows]); ik_hi = pd.Series(mk[rows] + '\x1f' + hi[rows])
            items, inv = np.unique(np.r_[ik_lo.to_numpy(object), ik_hi.to_numpy(object)], return_inverse=True)
            il, ih = inv[:len(rows)], inv[len(rows):]
            ek = pd.Series(mk[rows] + '\x1f' + lo[rows] + '\x1f' + hi[rows])
            edge, ekeys = pd.factorize(ek, sort=True)
            E = len(ekeys); first = np.zeros(E, np.int64); first[edge] = np.arange(len(rows))
            ei, ej = il[first], ih[first]
            mat, mkeys = pd.factorize(pd.Series(mk[rows]), sort=True)
            emat = mat[first]
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            n = len(items)
            g = coo_matrix((np.ones(E), (ei, ej)), shape=(n, n))
            ncomp, lab = connected_components(g, directed=False)
            M = len(mkeys)
            imat = np.zeros(n, np.int64); imat[ei] = emat; imat[ej] = emat
            n_m = np.bincount(imat, minlength=M); E_m = np.bincount(emat, minlength=M)
            c_m = np.bincount(imat[np.unique(lab, return_index=True)[1]], minlength=M)
            cyc = (E_m - n_m + c_m) >= 1
            if cyc.all():
                break
            rows = rows[cyc[mat]]
            if len(rows) == 0:
                raise ValueError('scope has no matrix with a cycle')
        self.rows = rows; self.edge = edge.astype(np.int64); self.y = yl[rows]
        self.ei, self.ej, self.emat = ei, ej, emat
        self.n, self.E, self.M = n, E, M
        self.unit = unit_code[rows]
        self.prompt = None if prompt_code is None else prompt_code[rows]
        self.rater = None if rater_code is None else rater_code[rows]
        self.item_names = items
        self.info = {'votes': int(len(rows)), 'edges': int(E), 'items': int(n), 'matrices': int(M),
                     'tie_share': float((self.y == .5).mean()) if len(rows) else None,
                     'units': int(len(np.unique(self.unit))) if len(rows) else 0}

    # --- curl cross-product of two halves
    def cross(self, wA, tA, wB, tB):
        m = (tA > 0) & (tB > 0)
        cnt = np.bincount(self.emat[m], minlength=self.M)
        m &= (cnt >= 3)[self.emat]
        if m.sum() < 3:
            return 0., 0.
        w = (tA + tB)[m]; i = self.ei[m]; j = self.ej[m]
        YA = np.log((wA[m] + .5) / (tA[m] - wA[m] + .5)); YB = np.log((wB[m] + .5) / (tB[m] - wB[m] + .5))
        n = self.n
        rhs = np.zeros((n, 2))
        for k, Y in enumerate((YA, YB)):
            rhs[:, k] = np.bincount(i, w * Y, n) - np.bincount(j, w * Y, n)
        if n <= 400:
            L = np.zeros((n, n))
            np.add.at(L, (i, i), w); np.add.at(L, (j, j), w); np.add.at(L, (i, j), -w); np.add.at(L, (j, i), -w)
            L[np.diag_indices(n)] += 1e-6
            s = np.linalg.solve(L, rhs)
        else:
            import scipy.sparse as sp
            from scipy.sparse.linalg import splu
            L = sp.coo_matrix((np.r_[w, w, -w, -w], (np.r_[i, j, i, j], np.r_[i, j, j, i])), shape=(n, n)).tocsc()
            L = L + 1e-6 * sp.identity(n, format='csc')
            s = splu(L).solve(rhs)
        rA = YA - (s[i, 0] - s[j, 0]); rB = YB - (s[i, 1] - s[j, 1])
        return float((w * rA * rB).sum()), float((w * YA * YB).sum())

    def T(self, credit, count, rng, S, n_units):
        """Ratio of sums over S whole-unit halvings. credit = half-credit wins of lo per vote copy, count = copies."""
        wT = np.bincount(self.edge, credit, self.E); tT = np.bincount(self.edge, count, self.E)
        num = den = 0.
        for _ in range(S):
            side = rng.random(n_units) < .5
            sA = side[self.unit]
            wA = np.bincount(self.edge, np.where(sA, credit, 0.), self.E)
            tA = np.bincount(self.edge, np.where(sA, count, 0.), self.E)
            a, b = self.cross(wA, tA, wT - wA, tT - tA)
            num += a; den += b
        return num / den if den > 0 else np.nan

    def edge_counts(self):
        W1 = np.bincount(self.edge, (self.y == 1).astype(float), self.E)
        Wt = np.bincount(self.edge, (self.y == .5).astype(float), self.E)
        W0 = np.bincount(self.edge, (self.y == 0).astype(float), self.E)
        return W1, Wt, W0


def fit_davidson(sc, W1, Wt, W0, ridge=1e-2, ties=True):
    """Joint MLE of item strengths and one log tie parameter per matrix with ties. Returns p1, pt per edge."""
    from scipy.optimize import minimize
    N = W1 + Wt + W0
    tie_m = np.bincount(sc.emat, Wt, sc.M); tot_m = np.bincount(sc.emat, N, sc.M)
    has = (tie_m > 0) if ties else np.zeros(sc.M, bool)
    hidx = -np.ones(sc.M, np.int64); hidx[has] = np.arange(has.sum())
    eh = hidx[sc.emat]; he = eh >= 0
    n = sc.n

    def unpack(x):
        s = x[:n]; th = np.full(sc.M, -np.inf); th[has] = x[n:]
        return s, th

    def f(x):
        s, th = unpack(x)
        d = np.clip(s[sc.ei] - s[sc.ej], -60, 60)
        nu = np.exp(th[sc.emat])
        Z = 2 * np.cosh(d / 2) + nu
        ll = (W1 - W0) * d / 2 - N * np.log(Z)
        ll = ll.sum() + (Wt[he] * th[sc.emat][he]).sum()
        gd = (W1 - W0) / 2 - N * np.sinh(d / 2) / Z
        gs = np.bincount(sc.ei, gd, n) - np.bincount(sc.ej, gd, n)
        gth = np.bincount(eh[he], (Wt - N * nu / Z)[he], has.sum())
        return -ll + ridge * (s * s).sum() / 2, np.r_[-gs + ridge * s, -gth]

    t = np.where(tot_m > 0, tie_m / np.maximum(tot_m, 1), 0)
    x0 = np.r_[np.zeros(n), np.log(np.maximum(2 * t[has] / np.maximum(1 - t[has], 1e-9), 1e-9))]
    r = minimize(f, x0, jac=True, method='L-BFGS-B', options={'maxiter': 5000, 'maxfun': 20000, 'gtol': 1e-7, 'ftol': 1e-15})
    s, th = unpack(r.x)
    d = np.clip(s[sc.ei] - s[sc.ej], -60, 60); nu = np.exp(th[sc.emat]); Z = 2 * np.cosh(d / 2) + nu
    p1, pt = np.exp(d / 2) / Z, nu / Z
    gnorm = float(np.abs(f(r.x)[1]).max())
    diag = {'converged': bool(r.success), 'iters': int(r.nit), 'grad_max': gnorm,
            'nu_median': float(np.median(np.exp(th[has]))) if has.any() else 0.,
            'tie_expected': float((N * pt).sum()), 'tie_observed': float(Wt.sum()),
            'loglik': float(-r.fun)}
    return p1, pt, diag


def null_model(sc, variant):
    W1, Wt, W0 = sc.edge_counts()
    if variant == 'edgetie':  # n95 ternary null: BT on the half-credit scale, per-edge empirical tie rate
        p, _, diag = fit_davidson(sc, W1 + Wt / 2, np.zeros_like(Wt), W0 + Wt / 2, ties=False)
        N = W1 + Wt + W0
        t = np.minimum(np.where(N > 0, Wt / np.maximum(N, 1), 0), 2 * np.minimum(p, 1 - p))
        return p - t / 2, t, diag
    return fit_davidson(sc, W1, Wt, W0)


def simulate(sc, p1, pt, k, rng):
    """Fresh outcomes for every vote copy: k copies per vote, Davidson / ternary probabilities of its edge."""
    a = p1[sc.edge]; t = pt[sc.edge]
    n1 = rng.binomial(k, np.clip(a, 0, 1))
    q = np.clip(np.divide(t, 1 - a, out=np.zeros_like(t), where=(1 - a) > 1e-12), 0, 1)
    nt = rng.binomial(k - n1, q)
    return n1 + .5 * nt, k.astype(float)

# ------------------------------------------------------------------ run one dataset


class Design:
    def __init__(self, df, split_by_vote=False):
        self.unit, self.n_units = codes(np.arange(len(df)) if split_by_vote else df.unit.to_numpy())
        pr = df['prompt'].to_numpy(object)
        ra = df['rater'].to_numpy(object)
        self.prompt, self.n_prompts = codes(pr) if pd.notna(pr).any() else (None, 0)
        self.rater, self.n_raters = codes(ra) if pd.notna(ra).any() else (None, 0)
        if self.prompt is None and self.rater is None:  # each vote its own cluster (Arena: one battle = one prompt)
            self.vote, self.n_votes = np.arange(len(df)), len(df)
        else:
            self.vote = None

    def weights(self, rng, rows, fixed=False):
        if fixed:
            return np.ones(len(rows), np.int64)
        k = np.ones(len(rows), np.int64)
        for c, n in ((self.prompt, self.n_prompts), (self.rater, self.n_raters)):
            if c is not None:
                k *= rng.multinomial(n, np.full(n, 1 / n))[c[rows]]
        if self.vote is not None:
            k *= rng.multinomial(self.n_votes, np.full(self.n_votes, 1 / self.n_votes))[rows]
        return k


G = {}  # fork-shared state for worker processes


def _rep(args):
    kind, seed = args
    rng = np.random.default_rng(seed)
    out = {}
    des = G['design']
    # design multiplicities drawn once per replicate on the global clusters, shared by every scope (joint bootstrap)
    kfull = des.weights(rng, np.arange(G['nrows']), fixed=(kind == 'null' and G['fixed']))
    for name, sc in G['scopes'].items():
        k = kfull[sc.rows]
        if kind == 'null':
            credit, count = simulate(sc, *G['models'][name][:2], k, rng)
        else:
            credit, count = sc.y * k, k.astype(float)
        out[name] = sc.T(credit, count, rng, G['S'], des.n_units)
    return out


def run_parallel(kind, R, seed, procs):
    import multiprocessing as mp
    seeds = [int(x.generate_state(1)[0]) for x in np.random.SeedSequence([seed, 2046, 0 if kind == 'null' else 1]).spawn(R)]
    res = []
    with mp.get_context('fork').Pool(procs) as pool:
        for k, r in enumerate(pool.imap(_rep, [(kind, s) for s in seeds], chunksize=max(1, R // (procs * 8)))):
            res.append(r)
            if (k + 1) % max(1, R // 10) == 0:
                progress(G['frac0'] + G['fracw'] * (k + 1) / R, {'stage': kind, 'done': k + 1})
                log(kind, k + 1, '/', R, round(time.time() - T0), 's')
    return {name: np.array([r[name] for r in res]) for name in G['scopes']}


def quant(x):
    x = x[np.isfinite(x)]
    if not len(x):
        return {}
    q = np.quantile(x, [.05, .5, .95, .99])
    return {'null_q05': q[0], 'null_q50': q[1], 'null_q95': q[2], 'null_q99': q[3], 'null_mean': x.mean(), 'null_sd': x.std()}


def cmd_run(args):
    variant = args.variant
    progress(0., {'stage': 'load'})
    df, scopes, meta = LOADERS[args.dataset]()
    if len(df) == 0:
        log('no data'); sys.exit(1)
    if variant == 'drop' and not (df.y == .5).any():
        log('no ties in', args.dataset, ': drop variant equals primary'); sys.exit(1)
    if variant == 'votesplit' and df['rater'].isna().all():
        log('no rater ids in', args.dataset, ': votesplit equals primary'); sys.exit(1)
    log(args.dataset, 'votes', len(df), 'tie share', float((df.y == .5).mean()), json.dumps(clean(meta)))
    des = Design(df, split_by_vote=(variant == 'votesplit'))
    sc_all = {}
    for name, spec in scopes.items():
        if args.scopes and name not in args.scopes.split(','):
            continue
        try:
            sc = Scope(df, spec, des.unit, des.prompt, des.rater, drop_ties=(variant == 'drop'))
        except ValueError as e:
            log('scope', name, 'skipped:', e); continue
        if sc.M == 0 or sc.E < 3:
            log('scope', name, 'has no matrix with a cycle: skipped', json.dumps(sc.info)); continue
        sc_all[name] = sc
        log('scope', name, json.dumps(sc.info))
    if not sc_all:
        log('no scope with data'); sys.exit(1)
    models = {}
    for name, sc in sc_all.items():
        p1, pt, diag = null_model(sc, variant)
        models[name] = (p1, pt, diag)
        log('fit', name, json.dumps(clean(diag)))
    G.update(scopes=sc_all, models=models, design=des, S=args.splits, nrows=len(df), fixed=(variant == 'fixed'))
    rng = np.random.default_rng([args.seed, 7])
    res = {'dataset': args.dataset, 'variant': variant, 'splits': args.splits, 'null_reps': args.null,
           'boot_reps': args.boot, 'meta': meta, 'scopes': {}}
    for name, sc in sc_all.items():
        r = dict(sc.info)
        r['T_obs'] = sc.T(sc.y, np.ones(len(sc.y)), rng, args.splits, des.n_units)
        r['T_obs_s200'] = sc.T(sc.y, np.ones(len(sc.y)), rng, 200, des.n_units)
        r['fit'] = models[name][2]
        if not np.isfinite(r['T_obs']):
            log('scope', name, 'T undefined (no edge seen in both halves): skipped'); continue
        res['scopes'][name] = r
        log('observed', name, r['T_obs'], 's200', r['T_obs_s200'])
    if not res['scopes']:
        log('no scope with a defined statistic'); sys.exit(1)
    G['scopes'] = {k: v for k, v in sc_all.items() if k in res['scopes']}
    progress(.1, {f'T_obs_{k}': v['T_obs'] for k, v in res['scopes'].items()})
    procs = args.procs or os.cpu_count()
    G.update(frac0=.1, fracw=.6 if args.boot else .85)
    null = run_parallel('null', args.null, args.seed, procs) if args.null else {}
    if args.boot:
        G.update(frac0=.7, fracw=.25)
        boot = run_parallel('boot', args.boot, args.seed, procs)
    else:
        boot = {}
    for name, r in res['scopes'].items():
        if name in null:
            x = null[name]; xf = x[np.isfinite(x)]
            r.update(quant(x))
            r['p_value'] = float((1 + (xf >= r['T_obs']).sum()) / (1 + len(xf)))
            r['reject_005'] = bool(r['p_value'] <= .05)
            r['excess_over_null_median'] = r['T_obs'] - r.get('null_q50', np.nan)
            r['null_finite'] = int(len(xf))
            r['null'] = x
        if name in boot:
            b = boot[name]; bf = b[np.isfinite(b)]
            r['boot_q025'], r['boot_q975'] = map(float, np.quantile(bf, [.025, .975]))
            r['boot_se'] = float(bf.std()); r['boot_mean'] = float(bf.mean())
            r['boot'] = b
    if boot and 'pooled' in boot:  # P6b: pooled minus within-prompt, same bootstrap replicates
        for name in boot:
            if name == 'pooled':
                continue
            g = boot['pooled'] - boot[name]; gf = g[np.isfinite(g)]
            res['scopes'][name]['pooling_gain'] = res['scopes']['pooled']['T_obs'] - res['scopes'][name]['T_obs']
            res['scopes'][name]['pooling_gain_q025'], res['scopes'][name]['pooling_gain_q975'] = map(float, np.quantile(gf, [.025, .975]))
            res['scopes'][name]['pooling_gain_prob_positive'] = float((gf > 0).mean())
    res['seconds'] = time.time() - T0
    text = json.dumps(clean(res))
    fn = f'{args.dataset}__{variant}.json'
    (RES / fn).write_text(text)
    store_put(fn, text)
    rows = []
    for name, r in res['scopes'].items():
        rows.append({k: v for k, v in r.items() if k not in ('null', 'boot', 'fit')} | {'scope': name, 'dataset': args.dataset, 'variant': variant})
    pd.DataFrame([clean(r) for r in rows]).to_csv(RES / f'{args.dataset}__{variant}.csv', index=False)
    p = res['scopes'].get('pooled') or next(iter(res['scopes'].values()))
    metrics = {'dataset': args.dataset, 'variant': variant, 'T_obs': p['T_obs'], 'T_obs_s200': p['T_obs_s200'],
               'p_value': p.get('p_value'), 'reject_005': int(bool(p.get('reject_005'))),
               'datasets_rejecting_bt_at_005': int(bool(p.get('reject_005'))),
               **{k: p.get(k) for k in ('null_q05', 'null_q50', 'null_q95', 'null_q99', 'boot_q025', 'boot_q975', 'votes', 'edges', 'items', 'tie_share')}}
    for name, r in res['scopes'].items():
        if name != 'pooled':
            metrics[f'{name}_T_obs'] = r['T_obs']; metrics[f'{name}_p_value'] = r.get('p_value')
            metrics[f'{name}_pooling_gain'] = r.get('pooling_gain')
    state = {'cyclic_share_kappa': p['T_obs'], 'exploitability_E0': None, 'regularized_gap_Etau': None,
             'max_real_eigenvalue': None, 'oscillation_amplitude': None}
    (OUT / 'result.json').write_text(json.dumps({'metrics': clean(metrics), 'state': clean(state), 'cost': 0.,
                                                 'tracking_url': '', 'seconds': time.time() - T0}, indent=1))
    progress(1., {'T_obs': p['T_obs'], 'p_value': p.get('p_value')})
    log('METRICS', json.dumps(clean(metrics)))


# ------------------------------------------------------------------ control: size of the test on BT-Davidson data


def cmd_size(args):
    """K synthetic datasets with the real design (same votes, raters, prompts) and outcomes drawn from the
    dataset's fitted BT-Davidson model; each is tested exactly as the data (fresh fit, R null replicates).
    Expected rejection rate at 0.05: 0.05 (or less if the design bootstrap is conservative)."""
    df, scopes, meta = LOADERS[args.dataset]()
    des = Design(df)
    spec = scopes['pooled']
    sc0 = Scope(df, spec, des.unit, des.prompt, des.rater)
    p1, pt, diag = null_model(sc0, 'primary')
    log('truth fit', json.dumps(clean(diag)), json.dumps(sc0.info))
    rng = np.random.default_rng([args.seed, 11])
    ps, Ts = [], []
    import multiprocessing as mp
    procs = args.procs or os.cpu_count()
    for k in range(args.k):
        credit, _ = simulate(sc0, p1, pt, np.ones(len(sc0.y), np.int64), rng)
        y = credit  # one copy per vote: credit is 1, .5 or 0
        d2 = df.iloc[sc0.rows].copy()
        # orient synthetic outcomes back to (a, b) of the rows
        a = sstr(d2[spec['items'][0]]).to_numpy(object); b = sstr(d2[spec['items'][1]]).to_numpy(object)
        d2['y'] = np.where(a < b, y, 1 - y)
        d2 = d2.reset_index(drop=True)
        dz = Design(d2)
        sc = Scope(d2, spec, dz.unit, dz.prompt, dz.rater)
        q1, qt, _ = null_model(sc, 'primary')
        G.update(scopes={'pooled': sc}, models={'pooled': (q1, qt, None)}, design=dz, S=args.splits, nrows=len(d2),
                 fixed=False, frac0=k / args.k, fracw=0)
        t = sc.T(sc.y, np.ones(len(sc.y)), rng, args.splits, dz.n_units)
        seeds = [int(x.generate_state(1)[0]) for x in np.random.SeedSequence([args.seed, 99, k]).spawn(args.null)]
        with mp.get_context('fork').Pool(procs) as pool:
            nl = np.array([r['pooled'] for r in pool.imap(_rep, [('null', s) for s in seeds], chunksize=4)])
        nl = nl[np.isfinite(nl)]
        ps.append((1 + (nl >= t).sum()) / (1 + len(nl))); Ts.append(t)
        progress((k + 1) / args.k, {'rejection_rate_005': float(np.mean(np.array(ps) <= .05))})
        if (k + 1) % 10 == 0:
            log('size', k + 1, 'rate', float(np.mean(np.array(ps) <= .05)))
    ps = np.array(ps)
    rate = float(np.mean(ps <= .05))
    m = {'dataset': args.dataset, 'k': args.k, 'null_reps': args.null, 'rejection_rate_005': rate,
         'rejection_rate_010': float(np.mean(ps <= .10)), 'p_mean': float(ps.mean()),
         'T_synthetic_mean': float(np.mean(Ts)), 'datasets_rejecting_bt_at_005': 0}
    (RES / f'size-{args.dataset}.json').write_text(json.dumps(clean({**m, 'p_values': ps, 'T': Ts})))
    store_put(f'control-size__{args.dataset}.json', json.dumps(clean({**m, 'p_values': ps})))
    (OUT / 'result.json').write_text(json.dumps({'metrics': clean(m), 'state': {'cyclic_share_kappa': float(np.mean(Ts))},
                                                 'cost': 0., 'tracking_url': ''}, indent=1))
    log('METRICS', json.dumps(clean(m)))


def cmd_repro(args):
    """Control: the observed statistic with n95's settings (S = 100 halvings) must reproduce n95's cross_unit."""
    df, scopes, meta = LOADERS[args.dataset]()
    des = Design(df)
    sc = Scope(df, scopes['pooled'], des.unit, des.prompt, des.rater)
    rng = np.random.default_rng([args.seed, 5])
    t = sc.T(sc.y, np.ones(len(sc.y)), rng, 100, des.n_units)
    m = {'dataset': args.dataset, 'repro_cross_unit_s100': t, **sc.info, 'datasets_rejecting_bt_at_005': 0}
    (OUT / 'result.json').write_text(json.dumps({'metrics': clean(m), 'state': {'cyclic_share_kappa': t}, 'cost': 0., 'tracking_url': ''}, indent=1))
    log('METRICS', json.dumps(clean(m)))

# ------------------------------------------------------------------ final read


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.
    for r, k in enumerate(o):
        run = max(run, min(1., (m - r) * p[k])); adj[k] = run
    return adj


def cmd_read(args):
    expect = [e for e in args.expect.split(',') if e]
    primary = [e for e in expect if e.endswith('__primary')]
    t_start = time.time(); t_primary = None
    while True:
        have = store_list()
        got = [e for e in expect if f'{e}.json' in have]
        progress(min(.9, len(got) / max(len(expect), 1)), {'files': len(got), 'expected': len(expect)})
        if all(f'{e}.json' in have for e in primary) and t_primary is None:
            t_primary = time.time()
        done = len(got) == len(expect) or (t_primary and time.time() - t_primary > args.grace_min * 60) \
            or time.time() - t_start > args.wait_h * 3600
        log('read poll', len(got), '/', len(expect), 'missing', [e for e in expect if e not in got][:12])
        if done:
            break
        time.sleep(60)
    data = {}
    for e in got:
        data[e] = json.loads(have[f'{e}.json'].download_as_text())
        (RES / f'{e}.json').write_text(json.dumps(data[e]))
    missing = [e for e in expect if e not in got]
    rows = []
    for e, d in data.items():
        for name, r in d['scopes'].items():
            rows.append({'dataset': d['dataset'], 'variant': d['variant'], 'scope': name,
                         **{k: r.get(k) for k in ('votes', 'edges', 'items', 'matrices', 'units', 'tie_share', 'T_obs', 'T_obs_s200',
                                                  'null_q05', 'null_q50', 'null_q95', 'null_q99', 'p_value', 'reject_005',
                                                  'boot_q025', 'boot_q975', 'pooling_gain', 'pooling_gain_q025',
                                                  'pooling_gain_q975', 'pooling_gain_prob_positive', 'null_finite')},
                         'null_reps': d['null_reps'], 'splits': d['splits'],
                         'fit_converged': (r.get('fit') or {}).get('converged'),
                         'tie_expected': (r.get('fit') or {}).get('tie_expected'), 'tie_observed': (r.get('fit') or {}).get('tie_observed')})
    t = pd.DataFrame(rows)
    if t.empty:
        log('no arm files found'); sys.exit(1)
    for (v, s), g in t.groupby(['variant', 'scope']):
        ok = g.p_value.notna()
        if ok.any():
            adj = holm(g.p_value[ok].to_numpy())
            t.loc[g.index[ok], 'p_holm'] = adj
            t.loc[g.index[ok], 'reject_holm_005'] = adj <= .05
    t = t.sort_values(['variant', 'scope', 'dataset'])
    t.to_csv(RES / 'n20-table-long.csv', index=False)
    prim = t[(t.variant == 'primary') & (t.scope == 'pooled')].set_index('dataset')
    # one row per dataset: primary test, then the secondary columns
    wide = prim[['votes', 'edges', 'items', 'units', 'tie_share', 'T_obs', 'null_q05', 'null_q50', 'null_q95', 'null_q99',
                 'p_value', 'reject_005', 'p_holm', 'reject_holm_005', 'boot_q025', 'boot_q975']].copy()
    for v in ('fixed', 'edgetie', 'drop', 'votesplit'):
        sv = t[(t.variant == v) & (t.scope == 'pooled')].set_index('dataset')
        wide[f'p_{v}'] = sv.p_value.reindex(wide.index); wide[f'T_{v}'] = sv.T_obs.reindex(wide.index)
    pp = t[(t.variant == 'primary') & (t.scope != 'pooled')]
    wide.to_csv(RES / 'n20-table.csv')
    pp.to_csv(RES / 'n20-table-per-prompt.csv', index=False)
    n_rej = int(prim.reject_005.fillna(False).astype(bool).sum())
    n_holm = int(prim.reject_holm_005.fillna(False).astype(bool).sum())
    md = ['# n20: one frozen tie-aware test of intransitivity per human dataset', '',
          f'Statistic: split-half cross-fitted curl share T (S = {int(prim.splits.iloc[0]) if len(prim) else "?"} whole-unit halvings, '
          'logit half-credit P, ties = 1/2). Null: parametric bootstrap from the fitted BT-Davidson model with a two-way '
          '(prompt x rater) cluster bootstrap of the design. One-sided p; Holm across datasets.', '',
          f'Datasets rejecting BT at 0.05: **{n_rej} of {len(prim)}** (Holm: {n_holm}). Missing arm files: {missing or "none"}.', '',
          '| dataset | votes | T_obs | null q05 | q50 | q95 | q99 | p | verdict | p Holm | boot 95% | p fixed | p edgetie | p drop | p votesplit |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    f = lambda x, d=4: '' if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f'{x:.{d}f}' if isinstance(x, (float, np.floating)) else str(x))
    for ds, r in wide.iterrows():
        md.append(f"| {ds} | {int(r.votes)} | {f(r.T_obs)} | {f(r.null_q05)} | {f(r.null_q50)} | {f(r.null_q95)} | {f(r.null_q99)} | "
                  f"{f(r.p_value)} | {'reject BT' if r.reject_005 else 'not rejected'} | {f(r.p_holm)} | [{f(r.boot_q025)}, {f(r.boot_q975)}] | "
                  f"{f(r.p_fixed)} | {f(r.p_edgetie)} | {f(r.p_drop)} | {f(r.p_votesplit)} |")
    md += ['', '## Per-prompt scopes (P6b: pooled minus within-prompt T, same bootstrap replicates)', '',
           '| dataset | scope | matrices | T_obs | null q50 | null q95 | p | pooled - within | 95% | P(gain > 0) |', '|---|---|---|---|---|---|---|---|---|---|']
    for _, r in pp.iterrows():
        md.append(f"| {r.dataset} | {r.scope} | {f(r.matrices, 0)} | {f(r.T_obs)} | {f(r.null_q50)} | {f(r.null_q95)} | {f(r.p_value)} | "
                  f"{f(r.pooling_gain)} | [{f(r.pooling_gain_q025)}, {f(r.pooling_gain_q975)}] | {f(r.pooling_gain_prob_positive, 3)} |")
    ctrl = {}
    for name, bl in have.items():
        if name.startswith('control-size__'):
            ctrl[name] = json.loads(bl.download_as_text())
    if ctrl:
        md += ['', '## Size control (synthetic BT-Davidson data on the real design)', '']
        for name, c in ctrl.items():
            md.append(f"- {c['dataset']}: rejection rate at 0.05 = {c['rejection_rate_005']:.3f} over {c['k']} synthetic datasets "
                      f"({c['null_reps']} null replicates each)")
    (RES / 'n20-table.md').write_text('\n'.join(md) + '\n')
    figure(data, RES / 'n20-null-vs-observed')
    p6b = pp[pp.pooling_gain.notna()]
    metrics = {'datasets_rejecting_bt_at_005': n_rej, 'datasets_rejecting_bt_holm_005': n_holm,
               'datasets_tested': int(len(prim)), 'files_found': len(got), 'files_missing': len(missing),
               'complete': int(not missing),
               'p6b_scopes_gain_positive_ci': int(((p6b.pooling_gain_q025 > 0)).sum()) if len(p6b) else 0,
               'p6b_scopes': int(len(p6b)),
               **{f'p_{ds}': r.p_value for ds, r in prim.iterrows()}, **{f'T_{ds}': r.T_obs for ds, r in prim.iterrows()}}
    state = {'cyclic_share_kappa': float(prim.T_obs.median()) if len(prim) else None}
    (OUT / 'result.json').write_text(json.dumps({'metrics': clean(metrics), 'state': clean(state), 'cost': 0.,
                                                 'tracking_url': '', 'missing': missing}, indent=1))
    log('\n'.join(md))
    log('METRICS', json.dumps(clean(metrics)))
    progress(1., metrics)


def figure(data, path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        prim = [(d['dataset'], d['scopes']['pooled']) for d in data.values() if d['variant'] == 'primary' and 'pooled' in d['scopes']]
        order = [x for x in DATASETS if any(x == p[0] for p in prim)]
        prim = sorted(prim, key=lambda p: order.index(p[0]))
        if not prim:
            return
        fig, ax = plt.subplots(figsize=(6.5, 0.42 * len(prim) + 1.2))
        for k, (ds, r) in enumerate(prim):
            x = np.array([v for v in r.get('null', []) if v is not None])
            if len(x):
                q = np.quantile(x, [.05, .5, .95, .99])
                ax.plot([q[0], q[2]], [k, k], color='#9aa5b1', lw=5, solid_capstyle='butt', zorder=1)
                ax.plot([q[3]], [k], marker='|', color='#52606d', ms=12, zorder=2)
                ax.plot([q[1]], [k], marker='|', color='#323f4b', ms=8, zorder=2)
            if r.get('boot_q025') is not None:
                ax.plot([r['boot_q025'], r['boot_q975']], [k, k], color='#0b6e99', lw=1.2, zorder=3)
            ax.plot([r['T_obs']], [k], 'o', color='#0b6e99' if r.get('reject_005') else '#e8833a', ms=6, zorder=4)
            ax.text(1.01, k, f"p={r.get('p_value', float('nan')):.3g}", transform=ax.get_yaxis_transform(), va='center', fontsize=8)
        ax.axvline(0, color='#cbd2d9', lw=.8, zorder=0)
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([], [], marker='o', ls='', color='#0b6e99', label='rejects BT (p <= 0.05)'),
                           Line2D([], [], marker='o', ls='', color='#e8833a', label='not rejected')],
                  fontsize=8, frameon=False, loc='lower right')
        ax.set_yticks(range(len(prim))); ax.set_yticklabels([p[0] for p in prim], fontsize=9); ax.invert_yaxis()
        ax.set_xlabel('cross-fitted curl share T (logit, ties = 1/2)', fontsize=9)
        ax.set_title('Observed T (dot; line = worker-block 95% bootstrap) vs BT-Davidson null\n(grey bar 5-95%, ticks median and 99%)', fontsize=9)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(str(path) + '.png', dpi=200); fig.savefig(str(path) + '.pdf')
        plt.close(fig)
    except Exception:
        log('figure failed', traceback.format_exc()[-500:])

# ------------------------------------------------------------------ selftest (synthetic, no download)


def cmd_selftest(args):
    """BT-Davidson truth -> T near its null and p not small; a planted cycle -> T above the null."""
    rng = np.random.default_rng(0)
    out = {}
    for label, cyc in (('bt', 0.), ('cyclic', .6)):
        n = 6; s = np.linspace(-1, 1, n)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        rows = []
        for (i, j) in pairs:
            d = s[i] - s[j] + cyc * np.sin(2 * np.pi * (i - j) / n)
            nu = .5; Z = 2 * np.cosh(d / 2) + nu
            p1, pt = np.exp(d / 2) / Z, nu / Z
            for r in range(300):
                u = rng.random(); y = 1. if u < p1 else (.5 if u < p1 + pt else 0.)
                rows.append((f'm{i}', f'm{j}', y, f'w{rng.integers(40)}', f'q{rng.integers(30)}'))
        df = pd.DataFrame(rows, columns=['a', 'b', 'y', 'unit', 'prompt']); df['rater'] = df['unit']
        des = Design(df)
        sc = Scope(df, dict(matrix=None, items=('a', 'b'), min_votes=1), des.unit, des.prompt, des.rater)
        p1, pt, diag = null_model(sc, 'primary')
        G.update(scopes={'pooled': sc}, models={'pooled': (p1, pt, diag)}, design=des, S=args.splits, nrows=len(df),
                 fixed=False, frac0=0, fracw=0)
        t = sc.T(sc.y, np.ones(len(sc.y)), rng, args.splits, des.n_units)
        nl = run_parallel('null', args.null, 0, args.procs or os.cpu_count())['pooled']
        bt = run_parallel('boot', 50, 0, args.procs or os.cpu_count())['pooled']
        out[label] = {'T': t, 'p': float((1 + (nl >= t).sum()) / (1 + len(nl))), 'null_q50': float(np.median(nl)),
                      'null_q95': float(np.quantile(nl, .95)), 'boot_sd': float(bt.std()), 'fit': diag}
        log('selftest', label, json.dumps(clean(out[label])))
    ok = out['cyclic']['p'] <= .05 and out['bt']['p'] > .01 and abs(out['bt']['fit']['tie_expected'] - out['bt']['fit']['tie_observed']) < 1
    m = {'selftest_ok': int(ok), 'p_bt': out['bt']['p'], 'p_cyclic': out['cyclic']['p'], 'T_bt': out['bt']['T'],
         'T_cyclic': out['cyclic']['T'], 'datasets_rejecting_bt_at_005': 0}
    (OUT / 'result.json').write_text(json.dumps({'metrics': clean(m), 'state': {}, 'cost': 0., 'tracking_url': ''}))
    if os.environ.get('LOOP_GCS_DIR'):  # the shared prefix must be writable and listable from the arms
        store_put('smoke__store-check.json', json.dumps({'run': os.environ.get('LOOP_RUN_ID')}))
        names = list(store_list())
        log('store list', shared_prefix(), names[:20])
        if 'smoke__store-check.json' not in names:
            log('STORE CHECK FAILED'); sys.exit(1)
        m['store_ok'] = 1
        (OUT / 'result.json').write_text(json.dumps({'metrics': clean(m), 'state': {}, 'cost': 0., 'tracking_url': ''}))
    if args.dataset:
        # quick end-to-end on one real dataset with few replicates (store write skipped)
        os.environ.pop('LOOP_GCS_DIR', None)
        a2 = argparse.Namespace(dataset=args.dataset, variant='primary', null=16, boot=8, splits=4, seed=0,
                                procs=args.procs, scopes='')
        cmd_run(a2)
        r = json.loads((OUT / 'result.json').read_text())
        r['metrics'].update(m)
        (OUT / 'result.json').write_text(json.dumps(r))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'size', 'repro', 'read', 'selftest'])
    ap.add_argument('dataset', nargs='?', default='')
    ap.add_argument('--variant', default='primary', choices=['primary', 'fixed', 'edgetie', 'drop', 'votesplit'])
    ap.add_argument('--null', type=int, default=2000)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--splits', type=int, default=32)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--procs', type=int, default=0)
    ap.add_argument('--scopes', default='')
    ap.add_argument('--k', type=int, default=200)
    ap.add_argument('--expect', default='')
    ap.add_argument('--wait-h', type=float, default=3.5)
    ap.add_argument('--grace-min', type=float, default=25)
    args = ap.parse_args()
    progress(0., {'stage': args.cmd})
    {'run': cmd_run, 'size': cmd_size, 'repro': cmd_repro, 'read': cmd_read, 'selftest': cmd_selftest}[args.cmd](args)


if __name__ == '__main__':
    main()
