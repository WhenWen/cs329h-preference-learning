"""Reproduce post-storage process startup and preserve worker death evidence."""
import argparse,json,multiprocessing as mp,os,time,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from sim.n23.prepare import fetch
from sim.n23.extend import worker_extend,resource_snapshot
from sim.n16b import driver as d


def task(index):
    P=d.flow.balanced(3,.2)
    rec=dict(P=P,matrix_sha256='pool-control',cyclic_share_kappa=1.)
    row=dict(matrix=0,matrix_sha256='pool-control',tau=.3,lam=1.,alpha=12.,start='small',size=.001,
             kind='flow',algo='dpo',cell_key=str(index),resolved=False,agree=False,label='timeout')
    result=worker_extend(row,rec,30)
    assert result['resolved'] and result['agree'] and result['label']=='converged',result
    return dict(pid=os.getpid(),index=index,row=result)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--method',choices=['fork','spawn'],required=True);a=ap.parse_args()
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    # Same cloud client startup as production, before worker construction.
    raw=fetch('gs://marin-us-central1/kaiyuew/research-loop/rloop-73aae347-r23264/keep/run/extension-00004.json.gz')
    assert raw
    d.write(out/'resources-before.json',resource_snapshot())
    pool=ProcessPoolExecutor(64,mp_context=mp.get_context(a.method));rows=[];processes=[]
    try:
        futures=[pool.submit(task,i) for i in range(64)]
        processes=list(pool._processes.values())
        for f in as_completed(futures):
            rows.append(f.result());d.progress(out,len(rows)/64,completed=len(rows))
    except BaseException:
        time.sleep(.2)
        evidence=[dict(pid=p.pid,exitcode=p.exitcode,alive=p.is_alive()) for p in processes]
        d.write(out/'worker-exits.json',evidence);print('WORKER_EXITS',json.dumps(evidence),flush=True)
        raise
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
    assert len(rows)==64
    d.write(out/'cells.json',rows)
    d.write(out/'result.json',dict(metrics=dict(control_pass=1,cells=64,workers_seen=len({r['pid'] for r in rows})),
        state={k:rows[0]['row'].get(k) for k in ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa']},cost=8*(time.monotonic()-start)/3600,tracking_url=''))
if __name__=='__main__':main()
