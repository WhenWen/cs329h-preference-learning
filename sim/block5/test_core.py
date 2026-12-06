"""Independent numerical controls; run on a compute host only."""
import numpy as np
from scipy.special import expit, softmax
from core import basis, bt_fit, equation, solve, gap, diagnostics


def check():
    from families import families
    cases = families()
    assert len(cases) == 317, len(cases)
    for case in cases:
        P = case["P"]
        assert P.ndim == 2 and P.shape[0] == P.shape[1]
        assert np.all((P > 0) & (P < 1))
        assert np.max(abs(P + P.T - 1)) < 1e-14
        if case["group"].startswith("F4k"):
            from core import cyclic_share
            assert abs(cyclic_share(P) - int(case["group"][-1]) / 4) < 1e-12
    rng = np.random.default_rng(73)
    n = 6
    s = rng.normal(size=n); s -= s.mean()
    P = expit(s[:, None] - s[None, :])
    errors = []
    for _ in range(5):
        mu = rng.dirichlet(np.ones(n)*2)
        r, residual = bt_fit(P, mu)
        errors.extend([np.max(abs(r-s)), residual])
    for alg in ('ipo', 'dpo'):
        P = np.full((3,3), .5)
        for i in range(3):
            P[i,(i+1)%3] = .8; P[(i+1)%3,i] = .2
        z, residual, ok = solve(P,.1,alg)
        assert ok
        errors.extend([residual, np.max(abs(softmax(basis(3)@z)-1/3))])
    # Analytic derivative checked away from any root and with nonuniform rho/nu.
    P = expit(rng.normal(size=(6,6))); P = .5+(P-P.T)/2
    Q = basis(6); z = rng.normal(size=5)
    rho = rng.dirichlet(np.ones(6)); nu = rng.dirichlet(np.ones(6))
    for alg in ('ipo','dpo'):
        f, j = equation(z,P,.17,alg,.63,nu,rho)
        h = 1e-5; eye = np.eye(5)
        numeric = np.column_stack([(equation(z+h*e,P,.17,alg,.63,nu,rho)[0]-equation(z-h*e,P,.17,alg,.63,nu,rho)[0])/(2*h) for e in eye])
        errors.append(np.max(abs(j-numeric)))
    z, residual, ok = solve(P,.17,'ipo',rho=rho)
    assert ok
    p = softmax(Q@z)
    errors.extend([gap(P,p,.17,rho), residual])
    # T4c sign control, including all five locations used by sim/check.py.
    for n,c in ((3,.3),(5,.2),(9,.1)):
        P = np.full((n,n),.5)
        for i in range(n):
            for d in range(1,(n+1)//2):
                P[i,(i+d)%n]=.5+c; P[(i+d)%n,i]=.5-c
        Q = basis(n); beta=max(abs(np.linalg.eigvals(P-.5).imag)); om=4*beta/(n*.1)
        hi=((om*om-2)+om*np.sqrt(om*om-4))/2; lo=1/hi
        for alpha,expected in ((4*n*lo/3,-1),(4*n*lo*1.2,1),(4*n,1),(4*n*hi/1.2,1),(4*n*hi*3,-1)):
            H=np.eye(n-1)/(4*n); K=-(Q.T@(P-.5)@Q)/n**2
            J=np.block([[-alpha*H,-alpha*K],[np.eye(n-1)/.1,-np.eye(n-1)]])
            assert np.sign(max(np.linalg.eigvals(J).real)) == expected
    # Lyapunov identity in check2.py, using an independent finite difference.
    n=6; P=expit(rng.normal(size=(n,n))); P=.5+(P-P.T)/2
    rho=rng.dirichlet(np.ones(n)*3); mu=rng.dirichlet(np.ones(n)); tau=.2
    br=softmax(np.log(rho)+(P-.5)@mu/tau); h=1e-6
    derivative=(gap(P,mu+h*(br-mu),tau,rho)-gap(P,mu-h*(br-mu),tau,rho))/(2*h)
    errors.append(abs(derivative+gap(P,mu,tau,rho)+tau*np.sum(br*np.log(br/mu))))
    assert max(errors) < 1e-8, errors
    return float(max(errors))
