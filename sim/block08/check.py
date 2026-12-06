"""Remote-only mathematical contract; no sampled training in this check."""
import importlib.util
import json
import os
from pathlib import Path
import numpy as np
import torch


def check():
    assert importlib.util.find_spec('sim.block08.model'), 'block08 model not implemented'
    from sim.block08.model import (Network, circular, alpha_grid, center, features,
                                   kernel, losses, linearization, direction)
    from sim.block08.n01_reference import Model, formula
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    P = circular()
    np.testing.assert_allclose(P + P.T, 1)
    np.testing.assert_allclose(P.sum(1), 4.5)
    alphas = alpha_grid()
    f = formula(9,.2,.05,36.,1.)
    assert alphas['center'] == 36
    assert alphas['below'] < f['alpha_edge_low'] < alphas['lower'] < 36
    assert 36 < alphas['upper'] < f['alpha_edge_high'] < alphas['above']
    # Sum over all ordered pairs: half BCE is required to obtain g, not 2g.
    r = torch.tensor(np.random.default_rng(1).normal(size=9)*.1, requires_grad=True)
    x = torch.tensor(np.random.default_rng(2).normal(size=9)*.1, requires_grad=True)
    p = x.detach().softmax(0)
    counts = p[:,None]*p[None,:]
    wins = counts*torch.tensor(P)
    lr,lx = losses(r,x,counts,wins,.05)
    gr,gx = torch.autograd.grad(lr+lx,(r,x))
    S = (r[:,None]-r[None,:]).sigmoid().detach()
    expected = p*((S-torch.tensor(P))@p)
    np.testing.assert_allclose(gr.numpy(),expected.numpy(),atol=1e-14)
    np.testing.assert_allclose(gx.numpy(),center(x.detach()-r.detach()/.05),atol=1e-14)
    Q = Model(9,.2,.05,36,1).Q
    Kr = np.eye(9)-np.ones((9,9))/9
    J = linearization(Kr,Kr,36,.05,P)
    ref = Model(9,.2,.05,36,1).jac(0,np.zeros(16))
    np.testing.assert_allclose(J,ref,atol=1e-12)
    feat=features()
    for size in (.001,1.):
        net=Network(feat,direction()*size)
        y=net(feat)
        np.testing.assert_allclose(y.detach().numpy(),direction()*size,atol=1e-12)
        K=kernel(net,feat)
        assert K.shape==(9,9)
        assert np.linalg.eigvalsh(Q.T@K@Q).min()>0
        assert all(v.requires_grad for v in net.parameters())
    from sim.block08.experiment import classify, observation
    from sim.block08 import read  # Import-check the cross-arm reader without running it.
    empty_dynamics=observation(0.,np.zeros(9),np.zeros(9),P-.5)
    short=classify([empty_dynamics])
    assert short['label']=='unresolved' and not short['label_resolved']
    assert 'exploitability_E0' in short and 'regularized_gap_Etau' in short
    trace=[observation(float(t),np.zeros(9),np.zeros(9),P-.5) for t in range(100)]
    assert classify(trace)['label']=='converged'
    assert classify(trace,False)['label']=='unresolved'
    from pypdf import PdfReader
    comments='\n'.join(page.extract_text() or '' for page in PdfReader('paper/preanalysis-graded.pdf').pages)
    root=Path(os.environ['LOOP_RUN_DIR']); root.mkdir(parents=True,exist_ok=True)
    out=root/'shared/results/block8'; out.mkdir(parents=True,exist_ok=True)
    (out/'graded-plan-extracted.txt').write_text(comments)
    metrics={'control_pass':1.,'label_agreement':1.,'oscillation_amplitude':0.,'checks':12}
    (root/'progress.jsonl').write_text(json.dumps({'fraction':1.,'metrics':metrics})+'\n')
    (root/'result.json').write_text(json.dumps({'metrics':metrics,'state':{'scope':'mathematical qualification, no trajectory evidence'},'cost':0.,'tracking_url':None}))
    (out/f'qualification_{os.environ["LOOP_RUN_ID"]}.json').write_text((root/'result.json').read_text())
    print(json.dumps(metrics),flush=True)
    print(comments[-10000:],flush=True)

if __name__=='__main__':
    check()
