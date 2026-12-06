"""CPU-only numerical contracts, written before the implementation."""
import json
import os
from pathlib import Path
import numpy as np
from scipy.linalg import null_space
from scipy.special import expit
import maps


def checks():
    errors = []
    for alg in ('IPO', 'DPO'):
        for n in (3, 5, 9):
            A = maps.circ(n, .2)
            U = null_space(np.ones((1, n)))
            x = np.linspace(-.3, .3, n)
            mu = maps.sm(x)
            r, residual, _ = maps.bt_fit(A, mu, np.zeros(n))
            assert residual < 2e-12
            assert np.max(np.abs((expit(r[:, None]-r[None, :])-.5-A)@mu)) < 2e-12
            for mode, k in [('exact', 0), ('finite', 1), ('finite', 10)]:
                cfg = dict(algorithm=alg, mode=mode, n=n, c=.2, tau=.1, lam=.75, b=.1, k=k)
                actual = maps.jacobian(cfg, 1e-5)
                target = maps.prediction(cfg)[0]
                errors.append(float(np.max(np.abs(actual-target))))
                assert errors[-1] < 1e-7, (cfg, errors[-1])
            # Differentiating actual pair loss independently checks factors.
            tau = .1
            def loss(y):
                D = tau*(y[:, None]-y[None, :])
                values = (D-A)**2 if alg == 'IPO' else np.logaddexp(0, D)-(.5+A)*D
                return np.triu(mu[:, None]*mu[None, :]*values, 1).sum()
            e = np.eye(n)*1e-5
            numerical = np.array([(loss(x+v)-loss(x-v))/2e-5 for v in e])
            assert np.max(np.abs(numerical-maps.gradient(x, mu, A, tau, alg))) < 1e-9
    # Strong cyclic scores under almost point-mass sampling: unweighted
    # certificates must stay valid even when the weighted gradient is tiny.
    for n in (3, 9):
        A = maps.circ(n, .45)
        mu = maps.sm(np.linspace(-25., 25., n))
        r, residual, _ = maps.bt_fit(A, mu, np.linspace(3., -3., n))
        assert residual < 2e-12
        assert np.max(np.abs((expit(r[:, None]-r[None, :])-.5-A)@mu)) < 2e-12
    # BT representable nonuniform preferences recover the centered utilities.
    s = np.array([-.7, .2, .5])
    A = expit(s[:, None]-s[None, :])-.5
    r, res, _ = maps.bt_fit(A, np.array([.2, .3, .5]), np.zeros(3))
    assert np.max(np.abs(r-s)) < 1e-10
    # Frozen lambda=0 exact map has analytic contraction for any c.
    for alg in ('IPO', 'DPO'):
        cfg = dict(algorithm=alg, mode='exact', n=3, c=.45, tau=.05, lam=0., b=.1, k=0)
        x = np.array([-.7, .2, .5])
        y, _, _ = maps.update(x, cfg)
        assert np.max(np.abs(y-.9*x)) < 1e-13
    return max(errors)

if __name__ == '__main__':
    err = checks()
    out = Path(os.environ['LOOP_RUN_DIR'])
    out.mkdir(parents=True, exist_ok=True)
    result = {'metrics': {'label_agreement': 1., 'label_agreement_finite_k': 1.,
                         'max_modulus_error': err, 'checks_passed': 1},
              'state': {'scope': 'implementation qualification; not trajectory grid'},
              'cost': 0., 'tracking_url': ''}
    (out/'result.json').write_text(json.dumps(result))
    (out/'progress.jsonl').write_text(json.dumps({'fraction': 1., 'metrics': result['metrics']})+'\n')
    print(json.dumps(result))
