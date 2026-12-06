"""Count-conserving R8 null crossover. All numerical execution is on CPU hosts."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.special import expit
from . import legacy_n19 as old

KEYS = old.FLAG_KEYS + ['cyc_triads', 'kappa', 'no_weak_cw_legacy_missing_as_ties']
HIGH = dict(style=10., coherence=30., alignment=10.)
OTHER = None


def load_other():
    # Archive has import-time positional CLI parsing; isolate that interface.
    global OTHER
    if OTHER is None:
        argv = sys.argv
        try:
            sys.argv = ['legacy_j0243']
            spec = importlib.util.spec_from_file_location('r7161_source', Path(__file__).with_name('legacy_j0243.py'))
            OTHER = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(OTHER)
        finally:
            sys.argv = argv
    return OTHER


def simulate(s, W, draws, rng, counts):
    N = W + W.T if counts == 'full' else W
    return old.simulate(s, N[None], draws, rng)[:, 0]


def validate_counts(W):
    if W.ndim != 3 or W.shape[1] != W.shape[2]:
        raise ValueError('counts must have shape (prompts,n,n)')
    if not np.all(np.isfinite(W)) or np.any(W < 0) or not np.all(W == np.round(W)):
        raise ValueError('counts must be finite nonnegative integers')
    if np.any(np.diagonal(W, axis1=-2, axis2=-1) != 0) or np.any(W.sum((1,2)) <= 0):
        raise ValueError('nonzero diagonal or empty prompt')


def classify(W):
    f = old.flags(W - W.swapaxes(-1, -2))
    f['no_weak_cw_legacy_missing_as_ties'] = f['no_weak_cw'].copy()
    covered = W + W.swapaxes(-1, -2) > 0
    eye = np.eye(W.shape[-1], dtype=bool)
    weak = ((W >= W.swapaxes(-1, -2)) & (covered | eye)).all(2)
    f['no_weak_cw'] = ~weak.any(1)
    return f


def stats(W):
    f, *_ = old.stat_batch(W[:, None], 'single')
    f.update(classify(W))
    return np.stack([f[k] for k in KEYS], axis=1).astype(float)


def evaluate(W, ridge, counts, fitter, draws, outer, inner, seed):
    rng = np.random.default_rng(seed)
    fit = (lambda x: old.bt_fit_batch(x, ridge)) if fitter == 'n19' else (lambda x: np.stack([load_other().bt_fit(w, ridge) for w in x]))
    s = fit(W[None])[0]
    x = stats(W[None])[0]
    z = simulate(s, W, draws, rng, counts)
    zz = stats(z)
    raw = zz.mean(0)
    outer_w = simulate(s, W, outer, rng, counts)
    outer_s = fit(outer_w)
    # Counts stay fixed within a bootstrap, exactly as in the original analysis.
    N = W + W.T if counts == 'full' else W
    inn = old.simulate_multi(outer_s, N[None], inner, rng)[:, 0]
    biases = stats(outer_w) - stats(inn).reshape(outer, inner, len(KEYS)).mean(1)
    bias = biases.mean(0)
    return dict(observed=x, raw=raw, corrected=raw + bias, bias=bias,
                raw_mc_var=zz.var(0, ddof=1) / draws,
                corrected_mc_var=zz.var(0, ddof=1) / draws + biases.var(0, ddof=1) / outer,
                strengths=s)


def independent_sampler(s, W, draws, seed, counts):
    """r7161's binomial sampler, with supplied counts and strengths for crossing."""
    n = len(s); ij = np.triu_indices(n, 1)
    N = W + W.T if counts == 'full' else W
    p = expit(s[:, None] - s[None, :])
    rng = np.random.default_rng(seed)
    z = np.zeros((draws, n, n))
    for b in range(draws):
        v = rng.binomial(N[ij].astype(int), p[ij])
        z[b][ij] = v
        z[b][(ij[1], ij[0])] = N[ij] - v
    return z


def worker(job):
    idx, W, ridge_hi, cfg, phase = job
    res = []
    other = load_other()
    for ridge_name, ridge in [('cv', ridge_hi), ('light', .01)]:
        s = old.bt_fit_batch(W[None], ridge)[0]
        so = other.bt_fit(W, ridge)
        fit_error = float(np.max(np.abs(s - so)))
        if fit_error > 1e-6:
            raise RuntimeError(f'fit mismatch {idx}: {fit_error}')
        for counts in ('directed', 'full'):
            # Same stream for every crossing: no seed selection after results.
            seed = 190000 + idx + (10000 if phase == 'control' else 0)
            z = simulate(s, W, 32, np.random.default_rng(seed), counts)
            zj = independent_sampler(s, W, 32, seed, counts)
            if not np.array_equal(z, zj):
                raise RuntimeError('samplers disagree at identical inputs')
            fs = classify(z)
            for b, w in enumerate(z):
                fj = other.majority_stats(w)
                assert fs['no_strict_cw'][b] == (not fj['strict_cw'])
                assert fs['no_weak_cw'][b] == (not fj['weak_cw'])
                assert fs['cyc_triads'][b] == fj['cyc_triads']
            got = evaluate(W, ridge, counts, 'n19', cfg['draws'], cfg['outer'], cfg['inner'], seed)
            got.update(index=idx, ridge=ridge, strength=ridge_name, counts=counts,
                       phase=phase, fitter_error=fit_error,
                       retained_count_fraction=float(np.triu(W if counts == 'directed' else W+W.T, 1).sum() / W.sum()))
            res.append(got)
    return res


def summarize(rows, nboot=4000):
    summary = []
    for strength in ('cv', 'light'):
        for counts in ('directed', 'full'):
            rr = sorted([r for r in rows if r['strength'] == strength and r['counts'] == counts], key=lambda r:r['index'])
            x = np.stack([r['observed'] for r in rr])
            rng = np.random.default_rng(1919)
            # Shared prompt resampling across variants and metric columns.
            ix = rng.integers(len(rr), size=(nboot, len(rr)))
            for estimator in ('raw', 'corrected'):
                q = np.stack([r[estimator] for r in rr])
                e = x - q
                bs = e[ix].mean(1)
                for k, key in enumerate(KEYS):
                    low, high = np.quantile(bs[:, k], [.025, .975])
                    summary.append(dict(strength=strength, counts=counts, estimator=estimator, metric=key,
                                        observed=float(x[:, k].mean()), null=float(q[:, k].mean()),
                                        excess=float(e[:, k].mean()), ci_low=float(low), ci_high=float(high),
                                        contains_zero=bool(low <= 0 <= high), prompts=len(rr),
                                        null_mc_se=float(np.sqrt(sum(r[estimator+'_mc_var'][k] for r in rr))/len(rr))))
    return summary


def csv_write(path, rows):
    with Path(path).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def execute(Ws, args, out, phase):
    cfg = dict(draws=args.draws, outer=args.outer, inner=args.inner)
    rows = []
    jobs = [(i, w, HIGH[args.view], cfg, phase) for i, w in enumerate(Ws)]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(worker, job) for job in jobs]
        for k, f in enumerate(as_completed(futures)):
            rows.extend(f.result())
            if (k + 1) % 20 == 0 or k + 1 == len(Ws):
                old.progress(out, (.10 if phase == 'control' else .52) + .40*(k+1)/len(Ws), phase=phase, prompts=k+1)
    old.write(out/f'{phase}-per-prompt.json', rows)
    summ = summarize(rows)
    csv_write(out/f'{phase}-summary.csv', summ)
    return rows, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--view', choices=old.CRITS, default='style')
    ap.add_argument('--draws', type=int, default=4000)
    ap.add_argument('--outer', type=int, default=100)
    ap.add_argument('--inner', type=int, default=100)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    out = Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    old.progress(out, 0., phase='checks')
    from .check import run, check_sparse
    run()
    check_sparse()
    if args.check:
        # End-to-end contracts without network: this is a code preflight, never prevalence.
        w = np.array([[0, 70, 60], [30, 0, 55], [40, 45, 0]], float)
        jobs = [(i, w, 10., dict(draws=50, outer=4, inner=5), 'control') for i in range(4)]
        rows = [r for j in jobs for r in worker(j)]
        ss = summarize(rows, 100)
        assert len(ss) == 8 * len(KEYS)
        old.write(out/'result.json', dict(metrics=dict(code_check_pass=1, control_pass=0), state=dict(scope='code check only', exploitability_E0=None, regularized_gap_Etau=None, max_real_eigenvalue=None, oscillation_amplitude=None, cyclic_share_kappa=None), cost=0., tracking_url=None))
        old.progress(out, 1., code_check_pass=1)
        return

    models, prompts, per, _ = old.build_view(args.view, out)
    assert len(prompts) == 282 and len(models) == 6
    Ws = np.stack([per[p]['full'][0] for p in prompts])
    validate_counts(Ws)
    pairs = np.triu_indices(len(models), 1)
    pair_counts = (Ws + Ws.swapaxes(-1,-2))[:, pairs[0], pairs[1]]
    missing = [dict(prompt=p, missing_pairs=int((pair_counts[i]==0).sum()),
                    absent_models=[models[j] for j in np.flatnonzero((Ws[i]+Ws[i].T).sum(1)==0)])
               for i,p in enumerate(prompts) if np.any(pair_counts[i]==0)]
    old.write(out/'missing-comparisons.json', missing)
    old.log(out, 'COUNT VALIDATION', 'integer nonnegative counts', 'prompts with missing pairs', len(missing),
            'first examples', missing[:3])
    refs = {r['prompt']:r for r in csv.DictReader(Path(__file__).with_name('r7161-reference.csv').open()) if r['crit']==args.view}
    assert set(refs) == set(prompts), 'prompt mismatch against r7161'
    for i, p in enumerate(prompts):
        f = load_other().majority_stats(Ws[i])
        assert Ws[i].sum() == float(refs[p]['m_votes']), 'vote count mismatch'
        assert f['strict_cw'] == (refs[p]['m_strict_cw']=='True')
        assert f['weak_cw'] == (refs[p]['m_weak_cw']=='True')
        assert f['cyc_triads'] == int(refs[p]['m_cyc_triads'])
    truths = old.bt_fit_batch(Ws, .01)
    hi = old.bt_fit_batch(Ws, HIGH[args.view])
    data = dict(models=models, prompts=prompts, counts=Ws, strengths_light=truths, strengths_cv=hi,
                source='Published integer votes; matched to every r7161 prompt total and majority flags',
                legacy_n19_commit='5e2237a8662f0a0a309144fedcdf693da48e3f17',
                legacy_j0243_commit='67a994eeb09d6592018f5017ba02f86acea4fbdb')
    old.write(out/'frozen-inputs.json', data)
    sha = hashlib.sha256((out/'frozen-inputs.json').read_bytes()).hexdigest()
    # A genuine BT control at FULL real counts, never legacy's directed-win counts.
    rng = np.random.default_rng(7)
    syn = np.stack([simulate(s, w, 1, rng, 'full')[0] for s,w in zip(truths, Ws)])
    assert np.array_equal(syn+syn.swapaxes(-1,-2), Ws+Ws.swapaxes(-1,-2))
    old.write(out/'synthetic-counts.json', syn)
    control_rows, control = execute(syn, args, out, 'control')
    qualify = {(r['strength'],r['counts'],r['estimator'],r['metric']):r['contains_zero'] for r in control}
    # Qualification is fixed before observing any real-data excess.
    rows, summary = execute(Ws, args, out, 'observed')
    for r in summary:
        r['control_pass'] = qualify[(r['strength'],r['counts'],r['estimator'],r['metric'])]
        r['reportable'] = r['control_pass'] and r['counts']=='full'
    csv_write(out/'prevalence.csv', summary)
    idx = {(r['strength'],r['counts'],r['estimator'],r['metric']):r for r in summary}
    # Exact telescoping path. Interactions available in the full factorial table.
    attribution=[]
    for key in KEYS:
        legacy_key = 'no_weak_cw_legacy_missing_as_ties' if key == 'no_weak_cw' else key
        a=idx['cv','directed','corrected',legacy_key]['null']
        a_graph=idx['cv','directed','corrected',key]['null']
        b=idx['cv','full','corrected',key]['null']
        c=idx['light','full','corrected',key]['null']
        d=idx['light','full','raw',key]['null']
        attribution.append(dict(metric=key, legacy_n19=a, repaired_counts=b, crossed_strength=c, j0243_raw=d,
                                missing_comparison_effect=a_graph-a, count_effect=b-a_graph, strength_effect=c-b, bias_correction_effect=d-c,
                                tie_effect=0., matching_filter_effect=0., sampler_dispersion_effect=0., total=d-a))
    csv_write(out/'attribution.csv', attribution)
    ref=json.loads(Path(__file__).with_name('r7161-reference.json').read_text())
    old.write(out/'crossfit-reference.json', dict(source_run='r7161', summary=ref.get('summary',{}).get(args.view),
                                               metrics={k:v for k,v in ref['metrics'].items() if k.startswith(args.view)}))
    candidates = [('light','full','corrected'),('light','full','raw'),('cv','full','corrected'),('cv','full','raw')]
    # Fixed preference order, requiring BOTH winner definitions to pass calibration.
    selected=next((v for v in candidates if all(qualify[v+(k,)] for k in ['no_weak_cw','no_strict_cw'])), None)
    metrics=dict(control_pass=int(selected is not None), prompts=len(prompts), count_conservation_pass=1,
                 identical_sampler_pass=1, identical_observed_ties_pass=1, reference_prompt_match_pass=1, prompts_with_missing_pairs=len(missing),
                 max_fit_difference=max(r['fitter_error'] for r in rows),
                 model_cross_curl_share=ref['metrics'][args.view+'_model_cross_curl_share'])
    if selected:
        for key in KEYS:
            r=idx[selected+(key,)]
            metrics[key+'_excess']=r['excess']
            metrics[key+'_control_pass']=int(r['control_pass'])
        metrics['share_no_condorcet_above_null']=idx[selected+('no_weak_cw',)]['excess']
        metrics['share_no_strict_condorcet_above_null']=idx[selected+('no_strict_cw',)]['excess']
    state=dict(exploitability_E0=None, regularized_gap_Etau=None,max_real_eigenvalue=None,oscillation_amplitude=None,
               cyclic_share_kappa=float(np.mean([r['observed'][KEYS.index('kappa')] for r in rows])),
               scope='Null calibration, not policy dynamics',input_sha256=sha, selected_null=selected,
               criterion=args.view,seconds=time.monotonic()-start)
    note=['# R8 null crossover: '+args.view, '',
          'Derived from code and verified by paired draws: the old n19 simulator consumed directed wins as total counts. '
          'Both independent-binomial samplers agree at identical strengths and counts. Strict winner and triangle classifiers agree; weak winner classifications differ on missing comparisons, preserved in the legacy metric. '
          'The exact vote-matching filter affects r7161 split-half curl only, not its prevalence.', '',
          'Measured controls and all prevalence excesses: control-summary.csv, prevalence.csv. '
          'Only reportable=true rows have both conserved counts and a synthetic-control band containing zero for that metric. '
          'These bands describe prompt sampling; null_mc_se records separate simulation uncertainty.', '',
          'Measured decomposition: attribution.csv. The full factorial supports alternative paths and interaction checks. '
          'The order shown is missing-comparison handling, counts, strength, then bias correction. Zero dispersion effect means the algorithms both use '
          'independent binomial votes; it is not a claim that human votes are independent.', '',
          'Existing cross-fitted curl from r7161 is preserved in crossfit-reference.json. '
          'Unweighted kappa here retains n19’s convention (missing edges imputed as neutral), not r7161’s vote-weighted observed-graph kappa. Missing-comparison prompts remain in the denominator; no_strict_cw and no_weak_cw mean no verified winner over all six models, not proof of a cycle. See missing-comparisons.json.', '',
          'Control-qualified candidate (fixed priority): '+str(selected),
          'Limits: one synthetic dataset, seed 7, with real prompt counts and light-ridge fitted BT truth; '
          'passing this control is evidence of calibration at these counts, not a universal guarantee. '
          'No significance-test decision or posterior probability is inferred from a single control band.']
    (out/'SUMMARY.md').write_text('\n'.join(note)+'\n')
    old.write(out/'result.json',dict(metrics=metrics,state=state,cost=0.,tracking_url=None))
    old.progress(out, 1., **metrics)
    print(json.dumps(metrics),flush=True)

if __name__ == '__main__':
    main()
