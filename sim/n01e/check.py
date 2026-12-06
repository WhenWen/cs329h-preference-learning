"""Compute-host preflight; never execute numerical checks on the owner host."""
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from sim.n01.experiment import Model, observation_times
from sim.n01e import experiment as e


def main():
    rows = e.load_parents()
    assert len(rows) == 254
    assert sum(e.region(r) == 'below_window' for r in rows) == 193
    assert sum(e.region(r) == 'above_window' for r in rows) == 18
    assert sum(e.region(r) == 'no_window' for r in rows) == 43
    assert all(r['start_size'] == 1 and not r['label_match'] and r['solver_success'] for r in rows)
    errors = []
    for n in (3, 5, 9):
        m = Model(n, .2, .05, 4., .75)
        y = np.linspace(-.4, .3, 2*(n-1))
        assert m.rhs(0, y).shape == y.shape
        errors.append(float(np.max(np.abs(m.jac(0, y)-approx_derivative(lambda z:m.rhs(0,z), y)))))
        assert errors[-1] < 1e-7
        for H in (100., 36161.11553625492, 226041.978372895):
            for factor in (10, 100):
                t = observation_times(factor*H, np.random.default_rng(0))
                assert t[-1] == factor*H and np.all(np.diff(t)>0)
                assert t[0] > (H if factor == 10 else 10*H)
        t = observation_times(100., np.random.default_rng(0))
        observed = e.measure(m, t, np.zeros((2*(n-1), len(t))))
        assert observed['label'] == 'converged'
        assert observed['oscillation_amplitude'] == 0
        assert observed['l1_tail_max'] < 1e-15
        # Uniform policy is not converged if a nonzero reward leaves a residual.
        yy = np.zeros((2*(n-1), len(t))); yy[0] = .1
        assert e.measure(m, t, yy)['label'] != 'converged'
    assert e.score(0) == 5371/5625
    assert e.score(254) == 1
    # Classification must not call every below-window nonconverged tail recovered.
    below = next(r for r in rows if e.region(r) == 'below_window')
    obs = dict(label='converged', monotone_min_p_rise=False, oscillation_amplitude=0)
    assert e.classify(below, obs) == 'below_window_slow_return'
    obs.update(label='diverged', monotone_min_p_rise=True)
    assert e.classify(below, obs) == 'face_starvation'
    obs['monotone_min_p_rise'] = False
    assert e.classify(below, obs) == 'other'
    # Exercise dense-output sampling and checkpoint resume on a synthetic
    # constant zero solution, not another frozen-grid experiment.
    with TemporaryDirectory() as directory:
        store=SimpleNamespace(root=Path(directory),run='synthetic',put=lambda p:None,
                              progress=lambda f,m:None)
        synthetic=dict(cell_id=999,n=3,c=0.,tau=.3,alpha=1.,lam=0.,horizon=100.,
                       max_real_eigenvalue=-1.,alpha_edge_low=None,alpha_edge_high=None)
        model=Model(3,0.,.3,1.,0.)
        first=e.integrate(store,model,synthetic,10,100.,np.zeros(4),time.monotonic()+60)
        assert first['label']=='converged' and first['horizon']==1000.
        replay=e.integrate(store,model,synthetic,10,100.,np.zeros(4),time.monotonic()+60)
        assert first==replay
        # A partial accepted-step checkpoint with no tail samples must resume.
        path=Path(directory)/'checkpoints/cell999_100H.npz'
        np.savez_compressed(path,t=2000.,y=np.zeros(4),target=10000.,filled=0,
                            states=np.empty((4,0)),nfev=12,njev=1)
        second=e.integrate(store,model,synthetic,100,1000.,np.zeros(4),time.monotonic()+60)
        assert second['label']=='converged' and second['horizon']==10000.
        assert second['nfev']>12 and second['tail_samples']==4096
    m = e.Store()
    metrics = dict(preflight_pass=1., below_window_share=193/254,
                   label_agreement_large_10H=e.score(0), label_agreement_large_100H=e.score(0),
                   checked_misses=254, jacobian_fd_max_error=max(errors))
    m.progress(1., metrics)
    m.result(metrics, dict(exploitability_E0=0., regularized_gap_Etau=0.,
                          max_real_eigenvalue=0., oscillation_amplitude=0., cyclic_share_kappa=1.),
             note='Synthetic checks only; exclude from scientific aggregation.')

if __name__ == '__main__': main()
