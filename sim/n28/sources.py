"""n28 (E5): every real cyclic preference matrix the campaign has, as one deterministic list per source.

Sources (each loader returns a list of dicts with id, source, P (interior, reciprocal), models, provenance):
  n16b     single-judge per-prompt logit-average matrices selected by n16b (sets a, b, c; r3308 selection), MT and AlpacaEval
  n16c     judge-pooled and single-order matrices selected by n16c for dynamics (modes all = n16h's 48, mt = 48, q35 = 24;
           q35 holds the Qwen3.5 ladder, thinking on and off, of the n16g snapshot that n16c froze)
  arena    Chatbot Arena P-hat by n11's frozen recipe (sim.r3.run_r3.get_matrix): main 100k/140k, imputed 140k, 7 strata
  r6       UltraFeedback criteria-as-voters cyclic prompts at their max-margin aspect weights (n17b), interiorized with
           eps = 1e-6 exactly as n17b did (P = .5 + (1 - 2 eps)(P - .5))
  rapidata Rapidata per-prompt human votes (n19): set a (no weak Condorcet winner in full data and both halves) and the
           seeded set c, for the views style, coherence, alignment, criteria; smoothed P as n19's dynamics used
RewardBench2 (n27) had not landed at launch; it is reported as missing, not silently dropped.
Every loader is deterministic; arms shard a source's list by index modulo the shard count.
"""
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARENA_SPECS = [('main', '100k'), ('main', '140k'), ('imputed', '140k')] + [
    (f'stratum:{s}', '140k') for s in ('code', 'math', 'creative', 'instr', 'hard', 'english', 'nonenglish')]
RAPIDATA_VIEWS = ('style', 'coherence', 'alignment', 'criteria')


def _rec(source, mid, P, models=None, **prov):
    P = np.asarray(P, float)
    return dict(source=source, id=mid, P=P, models=list(models) if models is not None else None, prov=prov)


def load_n16b():
    sel = json.loads((ROOT / 'sim/n16b/data/selection.json').read_text())
    recs = json.loads((ROOT / 'sim/n16b/data/sources.json').read_text())
    out = []
    for s in sel['selected']:
        r = recs[s['index']]
        out.append(_rec('n16b', f"n16b:{s['set']}:{r['judge']}:{r['id']}", r['matrices']['logit_average'], r['models'],
                        judge=r['judge'], prompt=r['id'], dataset=r.get('dataset'), set=s['set'], source_run=r['source_run']))
    return out


def load_n16c(modes=('all', 'mt', 'q35')):
    from sim.n16c import core
    items, sha = core.load()
    out = []
    for mode in modes:
        for rank, c in enumerate(core.candidates(items, mode)):
            out.append(_rec('n16c', f"n16c:{mode}:r{rank:02d}:{c['kind']}:{c['group']}:{c['rule']}:{c['dataset']}-{c['id']}",
                            c['P'], c['models'], mode=mode, rank=rank, kind=c['kind'], group=c['group'], rule=c['rule'],
                            dataset=c['dataset'], prompt=c['id'], judges=c['judges'], snapshot_sha256=sha,
                            n16h_set=bool(mode == 'all')))
    return out


def load_r6():
    d = json.loads((ROOT / 'real/n17b_data/dynamics-unique-sources.json').read_text())
    eps = 1e-6; out = []
    for x in d:
        P = np.asarray(x['P'], float)
        out.append(_rec('r6', f"r6:{x['id']}", .5 + (1 - 2 * eps) * (P - .5), x['models'], prompt=x['prompt_id'],
                        kind=x['kind'], weights=x['weights'], source_run=x['source_run'], interiorization_epsilon=eps))
    return out


def load_arena(specs=None):
    from sim.r3 import run_r3 as R
    out = []
    for spec, ds in (specs or ARENA_SPECS):
        models, P, N, info = R.get_matrix(spec, ds)
        out.append(_rec('arena', f'arena:{spec}:{ds}', P, models, spec=spec, dataset=ds,
                        **{k: v for k, v in info.items() if isinstance(v, (int, float, str)) and k not in ('spec', 'dataset')}))
    return out


def load_rapidata(views=RAPIDATA_VIEWS, out_dir='.'):
    from sim.n19 import rapidata as RD
    out = []
    for view in views:
        models, prompts, per, n_union = RD.build_view(view, out_dir)
        sel, mats, ncand = RD.select_dyn(view, per, prompts)
        for p, s in sel:
            P = np.asarray(mats[p]['full'][0], float)
            out.append(_rec('rapidata', f'rapidata:{view}:{s}:{p[:60]}', P, models, view=view, set=s, prompt=p,
                            n_set_c_candidates=ncand))
    return out


def load_control():
    """Known-answer toys. COMAL's tabular 3-cycle (Liu et al. 2024, sec. I): P[b > a] = P[c > b] = .9, P[a > c] = .8 (order a, b, c),
    and the balanced F1 tournament n = 5, c = .2 (maximal lottery and p_tau* both uniform). EGPO's Thm 1 predicts exact
    last-iterate convergence to p_tau* at its paper step on every cell."""
    P = np.full((3, 3), .5); P[1, 0], P[2, 1], P[0, 2] = .9, .9, .8
    P[0, 1], P[1, 2], P[2, 0] = .1, .1, .2
    F = np.full((5, 5), .5)
    for i in range(5):
        for d in (1, 2): F[i, (i + d) % 5] = .7; F[(i + d) % 5, i] = .3
    return [_rec('control', 'control:comal-3cycle', P, list('abc')), _rec('control', 'control:F1-n5-c0.2', F, [f'r{i}' for i in range(5)])]


LOADERS = dict(control=load_control, n16b=load_n16b, n16c=load_n16c, r6=load_r6, arena=load_arena, rapidata=load_rapidata)


def is_cyclic(P, tol=1e-12):
    """True when the strict-majority digraph has a directed cycle (a strongly connected component of size > 1)."""
    from scipy.sparse.csgraph import connected_components
    A = np.asarray(P) - .5
    k, lab = connected_components((A > tol).astype(int), directed=True, connection='strong')
    return bool(any(np.sum(lab == v) > 1 for v in range(k)))
