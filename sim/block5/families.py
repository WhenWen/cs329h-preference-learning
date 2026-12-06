"""Explicit frozen-grid completion choices; every P is saved with its results."""
import itertools
import numpy as np
from scipy.special import expit, ndtr


def families():
    out=[]
    def add(name,P,group,cubic=False,bt=False):
        out.append({'name':name,'P':P,'group':group,'cubic':cubic,'bt':bt})
    for cs in itertools.product((.1,.3),repeat=3):
        if len(set(cs))==1: continue
        P=np.full((3,3),.5)
        for (i,j),c in zip(((0,1),(1,2),(2,0)),cs): P[i,j]=.5+c; P[j,i]=.5-c
        add('F2_'+'_'.join(map(str,cs)),P,'F2',True)
    P=np.array([[.5,.55,.05],[.45,.5,.7],[.95,.3,.5]])
    add('F2_0.05_0.2_0.45',P,'F2',True)
    for n in (3,5):
        u=np.linspace(-1,1,n)
        for wi,w in enumerate(((1/3,1/3,1/3),(.4,.35,.25),(.5,.3,.2))):
            P=sum(weight*expit((s:=np.roll(u,k*(n//3)))[:,None]-s[None,:]) for k,weight in enumerate(w))
            add(f'F3_n{n}_w{wi}',P,'F3',True)
    rng=np.random.default_rng(0)
    # Reuse the same 20 base directions across kappa, matching total logit norm.
    for k in range(20):
        Y=rng.normal(size=(10,10)); Y=(Y-Y.T)/2
        u=Y.mean(axis=1); G=u[:,None]-u[None,:]; C=Y-G
        G/=np.linalg.norm(G); C/=np.linalg.norm(C)
        for ki,kappa in enumerate((0,.25,.5,.75,1)):
            P=expit(np.sqrt(90)*(np.sqrt(1-kappa)*G+np.sqrt(kappa)*C))
            add(f'F4_k{ki}_m{k:02}',P,f'F4k{ki}',ki==4,ki==0)
    for scale in (.5,2):
        u=scale*np.linspace(-1,1,10); D=u[:,None]-u[None,:]
        add(f'F5_bt_s{scale}',expit(D),'F5',bt=True)
        add(f'F5_probit_s{scale}',ndtr(D),'F5')
    rng=np.random.default_rng(0)
    for k in range(200):
        n=(3,5,10)[k%3]; U=rng.uniform(.05,.95,(n,n)); P=np.triu(U,1); P+=np.tril(1-P.T,-1); np.fill_diagonal(P,.5)
        add(f'RANDOM_{k:03}',P,'random',k<20)
    return out
