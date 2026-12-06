"""Independent averaged-update differentiation and revised input qualification."""
import json,os
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.linalg import block_diag,null_space
from scipy.special import softmax
from sim.n24.shared import response,evaluate,linearizations,tabular_spectra
from sim.n24.test_shared import run

def main():
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True);metrics=run()
    rng=np.random.default_rng(2);F=rng.normal(size=(9,3));slices=[slice(i,i+3) for i in [0,3,6]]
    for s in slices:F[s]-=F[s].mean(0)
    Q=np.linalg.qr(F)[0];U=block_diag(*[null_space(np.ones((1,3))) for _ in slices]);P=np.array([[.5,.7,.3],[.3,.5,.7],[.7,.3,.5]]);Ps=[P]*3;taus=np.array([.2,.3,.4]);bs=np.array([.5,1,.5]);b=np.repeat(bs,3);maximum=0.
    for alg in ['ipo','dpo']:
        ev=evaluate(np.zeros(3),Q,slices,Ps,taus,bs,alg);summary,_=linearizations(Q,slices,ev);H=ev[4];C=ev[5];fast=np.eye(3)-Q.T@(b[:,None]*Q);coupling=Q.T@(b[:,None]*H)@U;prob=U.T@C@Q
        for t in [0,99]:
            h=1/(t+2)
            def update(z):
                w=z[:3];mu=np.ones(9)/3+U@z[3:];target=np.concatenate([response(P,mu[s],tau,alg)[0] for s,tau in zip(slices,taus)]);ww=w+Q.T@(b*(target-Q@w));pp=np.concatenate([softmax(Q[s]@ww) for s in slices]);return np.r_[ww,(1-h)*z[3:]+h*U.T@(pp-np.ones(9)/3)]
            expected=np.block([[fast,coupling],[h*prob@fast,(1-h)*np.eye(6)+h*prob@coupling]]);eps=1e-5
            fd=np.column_stack([(update(eps*np.eye(9)[i])-update(-eps*np.eye(9)[i]))/(2*eps) for i in range(9)]);error=float(np.max(abs(fd-expected)));maximum=max(maximum,error);assert error<1e-6,(alg,t,error)
    rows=json.loads(Path('sim/n24/data/panel.json').read_text())['panel'];checked=0
    for row in rows:
        if row['stratum']!='cyclic':continue
        A=np.array(row['P'])-.5
        found=any((A[i,j]>1e-8 and A[j,k]>1e-8 and A[k,i]>1e-8) or (A[j,i]>1e-8 and A[k,j]>1e-8 and A[i,k]>1e-8) for i,j,k in combinations(range(len(A)),3))
        assert found,(row['id'],row['judge'],'not cyclic');checked+=1
    allspec={alg:tabular_spectra(rows,alg) for alg in ['ipo','dpo']}
    for alg,specs in allspec.items():
        for row,sp in zip(rows,specs):assert abs(sp['actual_map_spectral_radius']-row['configs'][alg]['map_spectral_radius'])<1e-8
    metrics.update(averaged_jacobian_control_pass=1.,averaged_jacobian_fd_error=maximum,selected_cyclic_prompts_verified=checked,tabular_spectrum_reproduction_pass=1.)
    (out/'result.json').write_text(json.dumps({'metrics':metrics,'state':{'tabular_spectra':allspec},'cost':0.,'tracking_url':None},indent=2));(out/'progress.jsonl').write_text(json.dumps({'fraction':1,'metrics':metrics})+'\n');print(json.dumps(metrics))
if __name__=='__main__':main()
