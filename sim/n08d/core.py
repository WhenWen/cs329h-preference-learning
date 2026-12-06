"""n08d core: two-timescale dynamics with a sampling floor (mu = (1-lam)/n + lam*p).

Three ways to run the same cell (F1 n = 9, c = .2, tau = .05):
  population  - the n01 ODE (sim/block08/n01_reference.Model, which already carries lam), LSODA rtol 1e-10;
  tabular     - direct reward/logit vectors, pairs and labels sampled (B per step), Euler steps of size dt;
  mlp         - n08's 16-64-1 tanh networks (same features, same init), same sampled losses, SGD or Adam.
The sampled steppers are plain numpy (about 30x faster than n08's torch loop); `torch_reference_check`
asserts they reproduce n08's torch code step by step before any arm trains.
Compute hosts only.
"""
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import expit, logsumexp, softmax, xlogy

from sim.block08.n01_reference import Model, formula, circular as _circular

N, C, TAU = 9, .2, .05
P = _circular(N, C)
A = P - .5
COLUMNS = ['time', 'E0', 'Etau', 'l1'] + [f'p{i}' for i in range(N)] + [f'r{i}' for i in range(N)] + [f'x{i}' for i in range(N)]


def direction():
    """C3 direction: default_rng(0).normal(n), centred, unit norm (same as n01 and n08)."""
    d = np.random.default_rng(0).normal(size=N)
    d -= d.mean()
    return d / np.linalg.norm(d)


def window(lam):
    f = formula(N, C, TAU, 36., lam)
    return f['alpha_edge_low'], f['alpha_edge_high']


def point_alpha(point, lam):
    """Named alpha values. below/center/above and lower=.54 are fixed by the node; edge points scale with lam."""
    fixed = dict(below=.04, lower=.54, center=36., above=3.6e4)
    if point in fixed:
        return fixed[point]
    lo, hi = window(lam)
    if point == 'loweredge':
        return 1.5 * lo
    if point == 'upperedge':
        return hi / 1.5
    return float(point)


def observation(t, r, x):
    p = softmax(x)
    ap = A @ p
    e0 = float(ap.max())
    etau = float(TAU * (logsumexp(ap / TAU) - math.log(N)) + TAU * np.sum(xlogy(p, p * N)))
    return [float(t), e0, etau, float(np.abs(p - 1 / N).sum()), *p.tolist(), *r.tolist(), *x.tolist()]


def theory_label(lam, alpha):
    f = formula(N, C, TAU, alpha, lam)
    return f, ('converged' if f['formula_stable'] else 'not converged')


def horizon_for(rate, stable):
    hmin = 100. if stable else 1000.
    requested = 30 / abs(rate) if rate != 0 else float('inf')
    return min(1e6, max(hmin, requested)), requested


# ---------------------------------------------------------------- readouts and labels

def escape(row_x, alpha):
    """Lock-in escape estimate (r0639): T_esc = tau * exp(D0/tau) / alpha, D0 = tau * logit gap between the
    leader k and the strongest response that beats k."""
    x = np.asarray(row_x)
    k = int(np.argmax(x))
    beaters = np.flatnonzero(A[:, k] > 0)
    gap = float(x[k] - x[beaters].max())
    log_t = math.log(TAU / alpha) + gap
    return dict(lockin_D0=TAU * gap, lockin_escape_time=float(math.exp(min(log_t, 700.))), lockin_log_escape_time=log_t)


def readout(trace, alpha, deterministic):
    a = np.asarray(trace)
    T = a[-1, 0]
    tail = a[a[:, 0] >= .8 * T]
    p = tail[:, 4:13]
    e0 = tail[:, 1]
    h = max(1, len(tail) // 2)
    leader = p.argmax(1)
    pmax = p.max(1)
    pol_range = float(np.ptp(p, axis=0).sum())
    pol_ratio = float(np.ptp(p[h:], axis=0).sum() / max(np.ptp(p[:h], axis=0).sum(), 1e-15))
    q = lambda v: float(np.diff(np.quantile(v, [.05, .95]))[0]) if len(v) > 1 else 0.
    qr = q(e0)
    qr_ratio = float(q(e0[h:]) / max(q(e0[:h]), 1e-15))
    pq = max(q(p[:, i]) for i in range(N))
    pq_ratio = float(max(q(p[h:, i]) for i in range(N)) / max(max(q(p[:h, i]) for i in range(N)), 1e-15))
    counts = np.bincount(leader, minlength=N)
    row = dict(horizon=float(T), tail_samples=int(len(tail)),
               oscillation_amplitude=float(np.ptp(e0)), E0_quantile_range=qr, E0_tail_half_ratio=qr_ratio,
               exploitability_E0=float(e0.mean()), E0_tail_min=float(e0.min()), E0_tail_max=float(e0.max()),
               regularized_gap_Etau=float(tail[:, 2].mean()), l1_tail_max=float(tail[:, 3].max()),
               l1_tail_mean=float(tail[:, 3].mean()), policy_range_sum=pol_range, policy_half_ratio=pol_ratio,
               policy_oscillation_amplitude=float(np.ptp(p, axis=0).max()), policy_quantile_range=pq,
               policy_half_ratio_q=pq_ratio, min_policy=float(p.min()), pmax_tail_min=float(pmax.min()), pmax_tail_mean=float(pmax.mean()),
               leader_index=int(counts.argmax()), leader_share=float(counts.max() / len(tail)),
               leader_switches=int((leader[1:] != leader[:-1]).sum()), leaders_visited=int((counts > 0).sum()),
               **escape(a[-1, 22:31], alpha))
    row['lockin_horizon_over_escape'] = float(math.exp(max(-700., min(700., math.log(T) - row['lockin_log_escape_time']))))
    locked = bool(pmax.min() > .99 and row['leader_switches'] == 0)
    if deterministic:
        conv = bool(row['l1_tail_max'] < 1e-6 and pol_range < 1e-6)
        osc = bool(pol_range > 1e-5 and .5 < pol_ratio < 2.)
        big = pol_range
    else:
        # Policy amplitude, not E0: on F1 a rotating wave keeps E0 almost constant (r0992: E0 range .0019 while
        # every p_i swings by .68), so an E0 threshold would call a large oscillation converged.
        conv = bool(pq < .02)
        osc = bool(pq >= .02 and .5 < pq_ratio < 2.)
        big = pq
    label = 'locked' if locked else 'converged' if conv else 'oscillating' if osc else 'drifting'
    row.update(label=label, sublabel=label, label_size=big)
    if label == 'locked' and row['lockin_horizon_over_escape'] < 1:
        row['sublabel'] = 'lock-in (transient)'
    return row


def apply_noise_test(primary, reference, factor):
    """Model-free quasi-cycle test (n07 q0009): a noise-driven tail amplitude falls like B^-1/2.
    A primary run that is not locked, with policy 5-95% range >= .02 whose range falls with slope <= -.35 at
    factor x B, is relabelled converged (quasi-cycle)."""
    slope = float(math.log(max(reference['policy_quantile_range'], 1e-300) / max(primary['policy_quantile_range'], 1e-300))
                  / math.log(factor))
    primary['noise_slope_vs_B'] = slope
    primary['noise_reference_label'] = reference['label']
    primary['noise_reference_E0_range'] = reference['E0_quantile_range']
    primary['noise_reference_policy_range'] = reference['policy_quantile_range']
    if primary['label'] in ('oscillating', 'drifting') and slope <= -.35:
        primary['label'] = 'converged'
        primary['sublabel'] = 'converged (quasi-cycle, amplitude ~ B^%.2f)' % slope
    return primary


def agree(label, reference):
    return float(label == reference)


def agree_theory(label, theory):
    return float((label == 'converged') == (theory == 'converged'))


# ---------------------------------------------------------------- population flow

def population(lam, alpha, size, horizon=None, tail_samples=16384):
    model = Model(N, C, TAU, alpha, lam)
    spec = np.linalg.eigvals(model.jac(0, np.zeros(2 * (N - 1))))
    rate = float(spec.real.max())
    f, theory = theory_label(lam, alpha)
    H, requested = horizon_for(rate, f['formula_stable'])
    if horizon is not None:
        H = float(horizon)
    rng = np.random.default_rng(0)
    rng.normal(size=N)  # consume n01's direction draw (n01 convention for the tail times)
    tail = .8 * H + .2 * H * np.sort(np.r_[0., rng.uniform(size=tail_samples - 2), 1.])
    times = np.unique(np.minimum(np.r_[np.linspace(0, .8 * H, 4000), tail], H))  # grid ends exactly at H (C4)
    y0 = np.tile(size * (model.Q.T @ direction()), 2)
    message = ''
    for method in ('LSODA', 'Radau'):
        sol = solve_ivp(model.rhs, (0, H), y0, method=method, jac=model.jac, rtol=1e-10, atol=1e-12, t_eval=times)
        if sol.success and sol.y.shape[1] == len(times) and np.isfinite(sol.y).all():
            break
        message += f'{method}: {sol.message}; '
    else:
        return dict(label='solver_failure', solver_success=False, solver_message=message, lam=lam, alpha=alpha,
                    start_size=size, max_real_eigenvalue=rate, theory_label=theory), None
    Q = model.Q
    trace = [observation(t, Q @ z[:N - 1], Q @ z[N - 1:]) for t, z in zip(sol.t, sol.y.T)]
    row = readout(trace, alpha, deterministic=True)
    row.update(lam=lam, alpha=alpha, start_size=size, solver_success=True, solver_method=method,
               max_real_eigenvalue=rate, formula_rate=f['formula_rate'], requested_horizon=requested,
               efolds=H * abs(rate), slow=bool(requested > 1e6), theory_label=theory,
               residual=float(np.linalg.norm(model.rhs(H, sol.y[:, -1]), ord=np.inf)),
               alpha_edge_low=f['alpha_edge_low'], alpha_edge_high=f['alpha_edge_high'], omega=f['omega'],
               cyclic_share_kappa=1.)
    row['theory_agreement'] = agree_theory(row['label'], theory)
    return row, trace


# ---------------------------------------------------------------- sampled steppers (numpy)

def center(v):
    return v - v.mean()


class Tabular:
    def __init__(self, init):
        self.params = [np.array(init, dtype=float)]

    def out(self):
        return self.params[0].copy()

    def grads(self, g):
        return [center(g)]


class MLP:
    """n08's Network: out = centre(head(tanh(hidden(features)))), weights in float64."""

    def __init__(self, feat, W1, b1, w2):
        self.F = feat
        self.params = [W1.copy(), b1.copy(), w2.copy()]

    def out(self):
        W1, b1, w2 = self.params
        self.h = np.tanh(self.F @ W1.T + b1)
        return center(self.h @ w2)

    def grads(self, g):
        W1, b1, w2 = self.params
        gc = center(g)
        dw2 = self.h.T @ gc
        dpre = np.outer(gc, w2) * (1 - self.h * self.h)
        return [dpre.T @ self.F, dpre.sum(0), dw2]


def kernel(net):
    net.out()
    rows = []
    for i in range(N):
        e = np.zeros(N)
        e[i] = 1.
        rows.append(np.concatenate([g.ravel() for g in net.grads(e)]))
    J = np.array(rows)
    return J @ J.T


def linearization(Kr, Kx, alpha, lam):
    from scipy.linalg import helmert
    Q = helmert(N, full=False).T
    Pi = np.eye(N) - np.ones((N, N)) / N
    H = Pi / (4 * N)
    coupling = -lam * A / (N * N)
    return np.block([[-alpha * Q.T @ Kr @ H @ Q, -alpha * Q.T @ Kr @ coupling @ Q],
                     [Q.T @ Kx @ Q / TAU, -Q.T @ Kx @ Q]])


def configure_step(Kr, Kx, alpha, lam, step_scale=1.):
    """n08's rule (sim/block08/model.configure_step) with the coupling scaled by lam."""
    ev = np.linalg.eigvals(linearization(Kr, Kx, alpha, lam))
    dt = min(.02, .2 / max(1., np.abs(ev).max()))
    stable = ev[ev.real < -1e-10]
    if len(stable):
        dt = min(dt, float(.25 * np.min(-2 * stable.real / np.abs(stable) ** 2)))
    return float(dt * step_scale), ev


class SGD:
    def __init__(self, params, lr):
        self.lr = lr

    def step(self, params, grads):
        for p, g in zip(params, grads):
            p -= self.lr * g

    def state(self):
        return {}

    def load(self, s):
        pass


class Adam:
    """torch.optim.Adam defaults (betas .9/.999, eps 1e-8, no weight decay), same arithmetic order."""

    def __init__(self, params, lr):
        self.lr = lr
        self.t = 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, params, grads):
        self.t += 1
        bc1 = 1 - .9 ** self.t
        bc2 = 1 - .999 ** self.t
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m += .1 * (g - m)  # torch lerp_
            v *= .999
            v += .001 * (g * g)
            denom = np.sqrt(v) / math.sqrt(bc2) + 1e-8
            p -= (self.lr / bc1) * (m / denom)

    def state(self):
        return dict(t=self.t, m=self.m, v=self.v)

    def load(self, s):
        self.t, self.m, self.v = s['t'], s['m'], s['v']


def sample(mu, batch, rng):
    probs = np.outer(mu, mu).ravel()
    probs = probs / probs.sum()
    counts = rng.multinomial(batch, probs).reshape(N, N)
    wins = rng.binomial(counts, P)
    return counts / batch, wins / batch


def step(R, X, ropt, xopt, lam, batch, rng):
    r = R.out()
    x = X.out()
    e = np.exp(x - x.max())
    p = e / e.sum()
    mu = (1 - lam) / N + lam * p
    counts, wins = sample(mu, batch, rng)
    S = expit(r[:, None] - r[None, :])
    M = counts * S - wins
    gr = .5 * (M.sum(1) - M.sum(0))
    gx = x - center(r) / TAU
    ropt.step(R.params, R.grads(gr))
    xopt.step(X.params, X.grads(gx))


def mlp_init(size, seed=0):
    """Exactly n08's networks: torch.manual_seed(seed); reward net, then policy net; head fit by lstsq so the
    centred outputs equal size * direction (zero-function head plus the 1e-3 C3 perturbation)."""
    import torch
    from sim.block08.model import Network, features
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(seed)
    feat = features()
    nets = [Network(feat, size * direction()) for _ in range(2)]
    F = feat.numpy().copy()
    out = []
    for net in nets:
        out.append(MLP(F, net.hidden.weight.detach().numpy().copy(), net.hidden.bias.detach().numpy().copy(),
                       net.head.weight.detach().numpy()[0].copy()))
    return out, nets, feat


def make_nets(kind, size, seed=0):
    if kind == 'tabular':
        d = size * direction()
        return Tabular(d), Tabular(d)
    (R, X), _, _ = mlp_init(size, seed)
    return R, X


def torch_reference_check(optimizer, lam, alpha, steps=300, batch=4096):
    """n08's torch MLP loop (Network, losses, torch SGD/Adam) vs the numpy stepper, same rng, same dt."""
    import torch
    from sim.block08.model import kernel as tkernel, losses
    torch.set_num_threads(1)
    (R, X), (rnet, xnet), feat = mlp_init(1e-3, 0)
    Kr, Kx = kernel(R), kernel(X)
    kerr = float(max(np.abs(Kr - tkernel(rnet, feat)).max(), np.abs(Kx - tkernel(xnet, feat)).max()))
    dt, _ = configure_step(Kr, Kx, alpha, lam)
    tcls = torch.optim.SGD if optimizer == 'sgd' else torch.optim.Adam
    ncls = SGD if optimizer == 'sgd' else Adam
    ropt_t, xopt_t = tcls(rnet.parameters(), lr=alpha * dt), tcls(xnet.parameters(), lr=dt)
    ropt, xopt = ncls(R.params, alpha * dt), ncls(X.params, dt)
    rng_t, rng_n = np.random.default_rng(0), np.random.default_rng(0)
    for _ in range(steps):
        r, x = rnet(feat), xnet(feat)
        p = x.detach().softmax(0).numpy()
        mu = (1 - lam) / N + lam * p
        counts, wins = sample(mu, batch, rng_t)
        lr_, lx_ = losses(r, x, torch.tensor(counts), torch.tensor(wins), TAU)
        ropt_t.zero_grad(set_to_none=True)
        xopt_t.zero_grad(set_to_none=True)
        (lr_ + lx_).backward()
        ropt_t.step()
        xopt_t.step()
        step(R, X, ropt, xopt, lam, batch, rng_n)
    with torch.no_grad():
        err = max(float(np.abs(rnet(feat).numpy() - R.out()).max()), float(np.abs(xnet(feat).numpy() - X.out()).max()))
    scale = float(np.abs(X.out()).max())
    return dict(kernel_error=kerr, trajectory_error=err, output_scale=scale, steps=steps, dt=dt)
