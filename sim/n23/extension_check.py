"""Numerical continuation qualification; run only on compute hosts."""
import argparse,importlib.util,json,os,time
from pathlib import Path
import numpy as np
from sim.n16b import driver as d
from sim.n23.dynamics import score,STATE


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,choices=[3,5],default=3);args=ap.parse_args()
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    assert importlib.util.find_spec('sim.n23.extend') is not None,'Missing state-preserving n23 continuation implementation'
    from sim.n23.extend import extend
    from sim.n23.extension_inventory import disposition
    assert disposition(dict(resolved=True))=='resolved'
    assert disposition(dict(t_end=1e9,resolved=False))=='horizon_cap'
    assert disposition(dict(label='converged',resolved=False))=='converged_theory_unqualified'
    P=d.flow.balanced(args.n,.2);rec=dict(P=P,matrix_sha256='control',cyclic_share_kappa=1.)
    base=dict(matrix=0,matrix_sha256='control',sources=['control'],tau=.3,lam=1.,alpha=12.,start='small',size=.001,
              kind='flow',algo='dpo',cell_key='control',resolved=False,agree=False,label='timeout')
    from sim.n23.extension_overlay import overlay
    old=dict(base,run='original',parent_cells_sha256='payload')
    update=dict(base,parent_run='original',parent_cells_sha256='payload',extension=True,label='converged',resolved=True,agree=True)
    joined=overlay({(0,'control'):old},[update],'extension')
    assert joined[(0,'control')]['original_record']==old
    try:overlay(joined,[update],'duplicate')
    except ValueError:pass
    else:raise AssertionError('Duplicate extension scored')
    checks=[]
    for kind,cut,end in [('flow',.4,1.),('finite_average',3.,10.)]:
        task=dict(base,kind=kind)
        full=extend(task,rec,max_time=end,cell_seconds=30)
        first=extend(task,rec,max_time=cut,cell_seconds=30)
        second=extend(first,rec,max_time=end,cell_seconds=30)
        keys=['r_end','x_end']+(['m_end'] if kind=='finite_average' else [])
        error=max(np.max(abs(np.array(full[k])-second[k])) for k in keys)
        assert error<2e-8,(kind,error)
        assert second['continuation_start_t']==cut and not second['restarted_without_checkpoint']
        if kind=='finite_average':
            assert not second['checkpoints'][-1]['full_decade']
        checks.append(dict(kind=kind,split_error=float(error)))
    partial=extend(base,rec,max_time=100.,cell_seconds=30,max_steps=1)
    assert partial['t_end']>0 and partial['r_end'] and not partial['resolved'],partial
    continued=extend(partial,rec,max_time=100.,cell_seconds=30)
    assert continued['continuation_start_t']==partial['t_end'] and not continued['restarted_without_checkpoint']
    try:extend(dict(base,resolved=True),rec)
    except ValueError:pass
    else:raise AssertionError('A resolved parent was repeated')
    rows=[]
    for kind,tau,lam,expected in [('flow',.3,1.,'converged'),('flow',.05,1.,'local_growth'),('flow',.05,0.,'converged'),('finite_average',.3,1.,'converged')]:
        r=extend(dict(base,kind=kind,tau=tau,lam=lam),rec,cell_seconds=90)
        assert r['label']==expected,(kind,tau,lam,r)
        assert r['resolved'] and r['agree'],r
        rows.append(r);d.progress(out,len(rows)/4,control_cells=len(rows))
    d.write(out/'control-cells.json',rows);d.write(out/'split-checks.json',checks)
    d.write(out/'result.json',dict(metrics=dict(control_pass=1,split_error_max=max(c['split_error'] for c in checks),**score(rows)),
        state={k:rows[-1].get(k) for k in STATE},cost=(time.monotonic()-start)/3600,tracking_url=''))
if __name__=='__main__':main()
