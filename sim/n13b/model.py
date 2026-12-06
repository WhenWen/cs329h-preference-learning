"""Analytic population flow reused from n01 commit a15f806; centered Helmert basis."""
import numpy as np
from scipy.linalg import helmert
from scipy.special import expit,softmax

def circular(n, c):
    d = (np.arange(n)[None, :] - np.arange(n)[:, None]) % n
    return .5 + c * np.where(d == 0, 0., np.where(d <= (n-1)//2, 1., -1.))


def basis(n):
    return helmert(n, full=False).T


class Model:
    def __init__(self, n, c, tau, alpha, lam):
        self.n, self.tau, self.alpha, self.lam = n, tau, alpha, lam
        self.P = circular(n, c)
        self.A = self.P - .5
        self.Q = basis(n)
        self.m = n-1

    def unpack(self, y):
        r, x = self.Q @ y[:self.m], self.Q @ y[self.m:]
        p = softmax(x)
        mu = (1-self.lam)/self.n + self.lam*p
        S = expit(r[:,None]-r[None,:])
        return r,x,p,mu,S

    def rhs(self, t, y):
        r,x,p,mu,S = self.unpack(y)
        g = mu*((S-self.P)@mu)
        return np.concatenate((-self.alpha*(self.Q.T@g), y[:self.m]/self.tau-y[self.m:]))

    def jac(self, t, y):
        r,x,p,mu,S = self.unpack(y)
        W = np.outer(mu,mu)*S*(1-S)
        H = np.diag(W.sum(axis=1))-W
        Dmu = np.diag((S-self.P)@mu)+mu[:,None]*(S-self.P)
        K = self.lam*Dmu@(np.diag(p)-np.outer(p,p))
        I = np.eye(self.m)
        return np.block([[-self.alpha*self.Q.T@H@self.Q, -self.alpha*self.Q.T@K@self.Q],
                         [I/self.tau,-I]])
