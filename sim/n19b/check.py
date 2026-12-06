"""Compute-host checks: regression first, then repaired sampler and fit invariants."""
import numpy as np
from . import legacy_n19 as old


def run():
    W = np.array([[0, 17, 8], [3, 0, 12], [12, 8, 0]], dtype=float)
    s = np.array([.5, 0., -.5])
    broken = old.simulate(s, W[None], 8, np.random.default_rng(0))[:, 0]
    # Reproduce the precise defect, not an incidental stochastic failure.
    assert not np.array_equal(broken[0] + broken[0].T, W + W.T)
    from .crossover import simulate, load_other, evaluate
    good = simulate(s, W, 16, np.random.default_rng(0), 'full')
    assert np.all(good + good.swapaxes(-1, -2) == W + W.T)
    bad = simulate(s, W, 8, np.random.default_rng(0), 'directed')
    assert np.array_equal(bad, broken)
    other = load_other()
    s0 = old.bt_fit_batch(W[None], .01)[0]
    s1 = other.bt_fit(W, ridge=.01)
    assert np.max(np.abs(s0 - s1)) < 1e-7
    f = old.flags(good - good.swapaxes(-1, -2))
    for i, w in enumerate(good):
        g = other.majority_stats(w)
        assert f['no_strict_cw'][i] == (not g['strict_cw'])
        assert f['no_weak_cw'][i] == (not g['weak_cw'])
        assert f['cyc_triads'][i] == g['cyc_triads']
    r = evaluate(W, .01, 'full', 'n19', 24, 4, 8, 0)
    assert len(r['raw']) == 7 and np.isfinite(r['corrected']).all()
    print('COUNT REGRESSION REPRODUCED; REPAIRED CONSERVATION, FITS, TIES AND SHAPES PASS', flush=True)

if __name__ == '__main__':
    run()


def check_sparse():
    from .crossover import validate_counts, classify, stats, KEYS, worker
    # Fourth model has no images: zero comparisons are missing, not tied votes.
    w = np.array([[0, 17, 8, 0], [3, 0, 12, 0], [12, 8, 0, 0], [0, 0, 0, 0]], float)
    validate_counts(w[None])
    legacy = old.flags((w-w.T)[None])
    corrected = classify(w[None])
    assert not legacy['no_weak_cw'][0]
    assert corrected['no_weak_cw'][0]
    assert not corrected['no_weak_cw_legacy_missing_as_ties'][0]
    from .crossover import load_other
    assert corrected['no_weak_cw'][0] == (not load_other().majority_stats(w)['weak_cw'])
    for bad in (w - .5, w + .5):
        try:
            validate_counts(bad[None])
        except ValueError:
            pass
        else:
            raise AssertionError('invalid counts accepted')
    rr = worker((0, w, 10., dict(draws=24,outer=4,inner=5), 'control'))
    assert all(len(r['raw']) == len(KEYS) for r in rr)
    print('SPARSE GRAPH: COUNTS PRESERVED; MISSING COMPARISONS DISTINGUISHED FROM TIES; BOTH CLASSIFIERS RETAINED', flush=True)
