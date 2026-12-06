"""Remote regression for the actual r0899 sparse-graph BT failure."""
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import networkx as nx
from .graph_experiment import load_data,prepare_groups,run_tests,init_worker,bootstrap_one,pooled_graph
from .experiment import write_json,progress,publish
from .core import fit_bt,fit_mixture

def main():
    out=Path(os.environ['LOOP_RUN_DIR']); (out/'results/10').mkdir(parents=True,exist_ok=True)
    progress(out,0,{})
    run_tests(out)
    args=SimpleNamespace(cache_prefix='gs://marin-us-central1/kaiyuew/research-loop/rloop-73aae347-r0790')
    df,models,_=load_data(out,args); support,contexts=prepare_groups(df,models)
    diagnostics=[]; errors=[]; maxgrad=0.
    for ctx in contexts:
        for kind in ['group','pool']:
            w,n=ctx['graph'].matrices(ctx[kind]); dg=nx.from_numpy_array(w>0,create_using=nx.DiGraph)
            row={'group':ctx['support']['name'],'kind':kind,'models':len(n),
                 'components':nx.number_connected_components(nx.from_numpy_array(n>0)),
                 'strong_components':nx.number_strongly_connected_components(dg)}
            try:
                fit=fit_bt(w,n)
                gradient=np.sum(n*fit['p']-w,axis=1)/np.triu(n,1).sum()
                residual=float(np.max(np.abs(gradient))); maxgrad=max(maxgrad,residual)
                row.update(loss=fit['loss'],score_residual=residual,iterations=fit.get('iterations'))
                assert residual<2e-7, row
            except (RuntimeError,AssertionError) as exc:
                row['error']=str(exc); errors.append(row)
            diagnostics.append(row)
        progress(out,.1+.5*len(diagnostics)/(2*len(contexts)),{'fits_checked':len(diagnostics),'errors':len(errors)})
    write_json(out/'results/10/bt_regression.json',diagnostics); publish(out)
    if errors: raise RuntimeError(f'Actual-data BT regression failures: {errors}')
    init_worker(contexts,len(df),16,4)
    samples=[bootstrap_one(s) for s in range(4)]
    assert all(np.isfinite(r['gain']) for r in samples)
    g,c=pooled_graph(df,models); w,n=g.matrices(c)
    # Exercise fractional-count EM M steps on the full pooled sparse graph.
    em=[fit_mixture(w,n,k,seed=0,restarts=1,maxiter=5) for k in [2,3]]
    write_json(out/'results/10/bt_regression.json',{'fits':diagnostics,'bootstrap_checks':len(samples),
              'em_checks':[{'k':r['k'],'loss':r['loss'],'loss_trace':r['loss_trace']} for r in em]})
    manifest=publish(out)
    write_json(out/'result.json',{'metrics':{'fits_checked':len(diagnostics),'max_score_residual':maxgrad,
               'bootstrap_checks':len(samples),'em_checks':len(em)},'state':{'artifacts':manifest},'cost':0.,'tracking_url':''})
    progress(out,1,{'fits_checked':len(diagnostics),'max_score_residual':maxgrad})

if __name__=='__main__': main()
