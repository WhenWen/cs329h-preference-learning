"""Final n01 read: aggregate existing measurements, no trajectories rerun."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
from google.cloud import storage
from scipy.special import softmax
from sim.n01.experiment import Store,Model,ALPHAS,LAMBDAS,summarize


def read_arm(item):
    bucket,key=item['source'][5:].split('/',1)
    prefix=key+'/keep/shared/results/block1/'
    b=storage.Client().bucket(bucket)
    files=[blob for blob in b.list_blobs(prefix=prefix)
           if blob.name.endswith('_'+item['run']+'.csv')]
    assert len(files)==1,(item['run'],[x.name for x in files])
    frame=pd.read_csv(io.BytesIO(files[0].download_as_bytes()))
    frame['source_run']=item['run']
    assert len(frame)==250 and frame.solver_success.all()
    assert not frame.duplicated(['n','c','tau','alpha','lam','start_size']).any()
    measured,_,_=summarize(frame)
    for k,v in measured.items():
        assert np.isclose(v,item['result']['metrics'][k],atol=1e-12), (item['run'],k,v)
    return frame


def figure(frame,size,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(3,3,figsize=(10,8))
    for i,n in enumerate((3,5,9)):
        for j,tau in enumerate((.05,.1,.3)):
            ax=axes[i,j]
            g=frame[(frame.n==n)&(frame.tau==tau)&(frame.start_size==size)]
            for label,col,marker in [('converged','#0072B2','o'),('limit cycle','#D55E00','^'),('diverged','#CC79A7','x')]:
                h=g[g.label==label]
                ax.scatter(h.u,h.omega,c=col,marker=marker,s=9,alpha=.65,label=label)
            u=np.geomspace(g.u.min(),g.u.max(),600)
            ax.plot(u,(u+1)/np.sqrt(u),'k-',lw=.9,label='Local boundary')
            ax.set(xscale='log',title=f'n={n}, tau={tau:g}',ylim=(-.25,g.omega.max()*1.1+.4))
            if i==2:ax.set_xlabel(r'$u=\alpha/(4n)$')
            if j==0:ax.set_ylabel(r'$\omega=4\lambda\beta_{max}/(n\tau)$')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=4,bbox_to_anchor=(.5,1.015),fontsize=8)
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(str(path)+'.'+ext,dpi=220,bbox_inches='tight')
    plt.close(fig)


def main():
    store=Store(); store.progress(0.,{})
    manifest=json.loads(Path('sim/n01/review_manifest.json').read_text())
    assert len(manifest)==45
    with ThreadPoolExecutor(max_workers=12) as pool:
        frames=list(pool.map(read_arm,manifest))
    frame=pd.concat(frames,ignore_index=True)
    keys=['n','c','tau','alpha','lam','start_size']
    assert len(frame)==11250 and not frame.duplicated(keys).any()
    for _,g in frame.groupby(['n','c','tau','lam','start_size']):
        np.testing.assert_allclose(sorted(g.alpha),ALPHAS,rtol=1e-14)
    assert set(frame.n)=={3,5,9} and set(frame.tau)=={.05,.1,.3}
    assert set(frame.c)=={.05,.1,.2,.3,.45} and set(frame.lam)==set(LAMBDAS)
    assert set(frame.start_size)=={.001,1.}
    recomputed=(frame.l1_tail_max<1e-6)&(frame.oscillation_amplitude<1e-6)&(frame.residual<1e-6)
    assert np.array_equal(recomputed,frame.label=='converged')
    assert np.array_equal(frame.label_match,recomputed==frame.formula_stable)
    metrics,state,boundaries=summarize(frame)
    small=frame[frame.start_size==.001].copy()
    ratios=[]
    for row in small.itertuples():
        m=Model(row.n,row.c,row.tau,row.alpha,row.lam)
        J=m.jac(0,np.zeros(2*(row.n-1)))
        ratios.append(abs(row.max_real_eigenvalue)/(1e-8*np.linalg.norm(J,2)))
    metrics['minimum_jacobian_margin_ratio']=float(min(ratios))
    metrics['neutral_cells_current_rule']=int(np.count_nonzero(np.array(ratios)<=1))
    metrics['small_start_cells']=len(small)
    metrics['large_start_cells']=int((frame.start_size==1.).sum())
    metrics['small_start_unstable_cells']=int((~small.formula_stable).sum())
    metrics['small_start_stable_cells']=int(small.formula_stable.sum())
    metrics['large_start_disagreements']=int((~frame[frame.start_size==1.].label_match).sum())
    metrics['large_agreement_shard_min']=float(min(f[f.start_size==1.].label_match.mean() for f in frames))
    metrics['large_agreement_shard_max']=float(max(f[f.start_size==1.].label_match.mean() for f in frames))
    metrics['shards']=len(frames)
    metrics['horizon_max']=float(frame.horizon.max())
    metrics['efolds_min']=float(frame.efolds.min())
    groups=[]
    for (n,tau),g in frame.groupby(['n','tau']):
        mm,_,_=summarize(g);groups.append(dict(n=int(n),tau=float(tau),**mm))
    disagreements=frame[(frame.start_size==1.)&~frame.label_match]
    counts=frame.groupby(['n','tau','lam','start_size','formula_stable','label']).size().reset_index(name='count')
    out=store.root/'shared/results/block1';out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/'final_cells.csv',index=False)
    pd.DataFrame(groups).to_csv(out/'final_n_tau_summary.csv',index=False)
    pd.DataFrame(boundaries).to_json(out/'final_boundaries.json',orient='records',indent=2)
    counts.to_csv(out/'final_label_counts.csv',index=False)
    disagreements.to_csv(out/'large_start_disagreements.csv',index=False)
    (out/'final_metrics.json').write_text(json.dumps(dict(metrics=metrics,state=state,source_runs=[x['run'] for x in manifest],review_run=store.run),indent=2))
    figs=store.root/'shared/figures';figs.mkdir(parents=True,exist_ok=True)
    figure(frame,.001,figs/'block1_phase_small')
    figure(frame,1.,figs/'block1_phase_large')
    for path in (store.root/'shared').rglob('*'):
        if path.is_file():store.put(path)
    store.progress(1.,metrics)
    store.result(metrics,state,artifacts_prefix='keep/shared',note='Read of existing r0712-r0756 tables; no simulation reruns. Original labels and thresholds preserved.')


if __name__=='__main__':main()
