"""Population maps in centered logits; no sampled training or random seeds."""
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares
from scipy.special import expit, softmax


def circ(n, c):
    A = np.zeros((n, n))
    for i in range(n):
        for d in range(1, (n-1)//2+1):
            A[i, (i+d) % n] = c
            A[(i+d) % n, i] = -c
    return A


def sm(x):
    return softmax(x)


def centered(x):
    return x-x.mean()


def bt_fit(A, mu, initial):
    """Newton solve of win-rate equations, avoiding tiny weighted gradients.

    Every returned fit has a certificate in the unweighted score equations.
    Adding the shift projector fixes the gauge without changing the equations.
    """
    n = len(mu)
    def fallback(reason):
        # Restart a trust-region least-squares solve at zero, rather than accept
        # an ill-conditioned Newton iterate or relax the residual certificate.
        U = null_space(np.ones((1, n)))
        def fun(z):
            reward = U@z
            return (expit(reward[:, None]-reward[None, :])-.5-A)@mu
        def jac(z):
            reward = U@z
            S = expit(reward[:, None]-reward[None, :])
            W = S*(1-S)*mu[None, :]
            return (np.diag(W.sum(axis=1))-W)@U
        sol = least_squares(fun, np.zeros(n-1), jac=jac, xtol=1e-14,
                            ftol=1e-14, gtol=1e-14, max_nfev=400)
        residual = float(np.max(np.abs(fun(sol.x))))
        if residual >= 2e-12:
            raise RuntimeError(f'BT fallback failed: {reason}, residual={residual}, min_mu={mu.min()}')
        print(f'BT certified fallback: {reason}; residual={residual}', flush=True)
        return U@sol.x, residual, 1000+sol.nfev
    r = centered(initial.copy())
    gauge = np.ones((n, n))/n
    for iteration in range(80):
        S = expit(r[:, None]-r[None, :])
        f = (S-.5-A)@mu
        residual = float(np.max(np.abs(f)))
        if residual < 2e-14:
            return r, residual, iteration
        W = S*(1-S)*mu[None, :]
        J = np.diag(W.sum(axis=1))-W
        try:
            delta = centered(np.linalg.solve(J+gauge, f))
        except np.linalg.LinAlgError:
            return fallback(f'singular Newton system, reward range={np.ptp(r)}')
        # A residual line search alone can accept a huge Newton step that
        # saturates sigmoid derivatives. Bound each proposed logit displacement.
        delta /= max(1., float(np.max(np.abs(delta)))/2.)
        scale = 1.
        for _ in range(40):
            candidate = centered(r-scale*delta)
            fnew = (expit(candidate[:, None]-candidate[None, :])-.5-A)@mu
            if np.max(np.abs(fnew)) < residual or np.max(np.abs(fnew)) < 2e-14:
                r = candidate
                break
            scale *= .5
        else:
            if residual < 2e-12:
                return r, residual, iteration
            return fallback(f'line search stalled, residual={residual}')
    return fallback(f'80 Newton iterations, residual={residual}')


def gradient(x, mu, A, tau, algorithm):
    if algorithm == 'IPO':
        return 2*tau*mu*(tau*(x-mu@x)-A@mu)
    S = expit(tau*(x[:, None]-x[None, :]))
    return tau*mu*((S-.5-A)@mu)


def calibration(cfg):
    if cfg['mode'] == 'exact':
        return cfg['b'], None
    n, tau, k = cfg['n'], cfg['tau'], cfg['k']
    h = (2 if cfg['algorithm'] == 'IPO' else .25)*tau*tau/n
    eta = -np.expm1(np.log1p(-cfg['b'])/k)/h
    d = -np.expm1(k*np.log1p(-eta*h))
    return float(d), float(eta)


def update(x, cfg, A=None, warm=None):
    if A is None:
        A = circ(cfg['n'], cfg['c'])
    mu = (1-cfg['lam'])/cfg['n'] + cfg['lam']*sm(x)
    if cfg['mode'] == 'finite':
        eta = cfg.get('eta')
        if eta is None:
            _, eta = calibration(cfg)
        y = x.copy()
        for _ in range(cfg['k']):
            y -= eta*gradient(y, mu, A, cfg['tau'], cfg['algorithm'])
            y = centered(y)
        return y, None, 0.
    residual = 0.
    if cfg['algorithm'] == 'IPO':
        reward = A@mu
    else:
        initial = np.zeros(cfg['n']) if warm is None else warm
        reward, residual, _ = bt_fit(A, mu, initial)
    y = (1-cfg['b'])*x + cfg['b']*reward/cfg['tau']
    return centered(y), reward, residual


def jacobian(cfg, step):
    n = cfg['n']
    U = null_space(np.ones((1, n)))
    A = circ(n, cfg['c'])
    J = np.column_stack([(update(step*v, cfg, A)[0]-update(-step*v, cfg, A)[0])/(2*step)
                         for v in U.T])
    return U.T@J


def prediction(cfg):
    n, tau = cfg['n'], cfg['tau']
    U = null_space(np.ones((1, n)))
    A = circ(n, cfg['c'])
    d, eta = calibration(cfg)
    factor = 1 if cfg['algorithm'] == 'IPO' else 4
    J = (1-d)*np.eye(n-1)+d*factor*cfg['lam']*(U.T@A@U)/(n*tau)
    return J, eta
