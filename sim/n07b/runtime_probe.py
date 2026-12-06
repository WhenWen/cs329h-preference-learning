"""Host-matched historical replay regression. Never loads production checkpoints."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

import llvmlite.binding as llvm
import numba
import numpy as np
import scipy
import wandb
from threadpoolctl import threadpool_info
from sim.block07.sample import simulate
from sim.block07.model import tail_stats
from sim.block07.run import Store
from sim.n07b.kernel import initialize, advance, rng_get
from sim.n07b.legacy_model import equilibrium
from sim.n07b.run import read_manifest

MANIFEST='gs://marin-us-central1/kaiyuew/research-loop/rloop-73aae347-r1089/shared/results/07b/r1089-manifest.json'
DIGEST='4be13dc175a12447959664a1c8bd047b45b41046fd9aae11fea2ffedb1e35180'
TARGETS={'0820e4cc70a81443':256,'201e49c892cd1dec':4096,'7bf27a5c0162628f':4096}

def hexes(a):return [float(v).hex() for v in np.asarray(a).ravel()]
def digest(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()

def fingerprint():
    return {'hostname':platform.node(),'python':platform.python_version(),'numpy':np.__version__,
            'scipy':scipy.__version__,'numba':numba.__version__,'llvm':llvm.llvm_version_info,
            'cpu':str(llvm.get_host_cpu_name()),'features':llvm.get_host_cpu_features().flatten(),
            'blas':threadpool_info(),'cpuinfo':Path('/proc/cpuinfo').read_text().split('\n\n')[0],
            'libc':platform.libc_ver(),'environment':{k:os.environ.get(k) for k in
                ['OPENBLAS_CORETYPE','NUMBA_CPU_NAME','NUMBA_CPU_FEATURES','NUMBA_ENABLE_AVX','NPY_DISABLE_CPU_FEATURES']}}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--profile',default='native');args=ap.parse_args()
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True);store=Store(out)
    run=wandb.init(project='cs329h-cycles',id=os.environ['LOOP_RUN_ID'],mode='online',config=vars(args))
    assert run.settings.mode=='online' and run.url
    manifest=read_manifest(MANIFEST,DIGEST);rows=[]
    runtime=fingerprint();print(json.dumps(runtime),flush=True)
    for cid,B in TARGETS.items():
        e=next(e for e in manifest['cells'] if e['cell_id']==cid);p=e['parameters'];P=np.array(e['P'])
        o=next(o for o in e['observations'] if o['B']==B)
        r,x=equilibrium(P,p['tau'],p['lam'],p['algorithm'])
        d=np.random.default_rng(0).normal(size=len(P));d-=d.mean();norm=np.linalg.norm(d);d/=norm
        ir=r+p['start']*d;ix=x+p['start']*d
        N=o['steps'];alpha=o['alpha'];h=o['actual_b'];first=int(.8*N);stride=max(1,int(np.ceil((N-first)/2000)))
        old,status,_=simulate(P,p['tau'],p['lam'],alpha,B,p['algorithm'],0.,N,0,h,ir,ix);oldrng=rng_get()
        rr,xx=initialize(ir,ix,0)
        rr,xx,new,states,newstatus=advance(P,p['tau'],p['lam'],alpha,B,p['algorithm'],h,rr,xx,0,N,first,stride)
        ref=np.array(o['tail_policy']);sparse=new[::max(1,len(new)//100)]
        error=float(np.max(abs(sparse-ref))) if sparse.shape==ref.shape else 1.
        amp=tail_stats(new,np.array(o['fixed_point']))['oscillation_amplitude']
        row={'cell_id':cid,'B':B,'source_run':o['run_id'],'norm_hex':float(norm).hex(),'direction_hex':hexes(d),
             'initial_r_hex':hexes(ir),'initial_x_hex':hexes(ix),'P_hex':hexes(P),'alpha_hex':float(alpha).hex(),
             'step_hex':float(h).hex(),'reference_error':error,'amplitude_error':abs(amp-o['oscillation_amplitude']),
             'original_chunked_equal':bool(np.array_equal(old,new)),'final_rng_equal':oldrng==rng_get(),
             'status_matches':int(newstatus)==o['undefined_fit_status'],'tail_hash':digest(new),'prefixes':[]}
        for n in [1,2,4,8,16,32,64,128,256,512,1024,2048,N]:
            rr,xx=initialize(ir,ix,0)
            rr,xx,_,_,st=advance(P,p['tau'],p['lam'],alpha,B,p['algorithm'],h,rr,xx,0,n,n,1)
            row['prefixes'].append({'steps':n,'r':hexes(rr),'x':hexes(xx),'rng':rng_get(),'status':int(st)})
        row['passed']=row['status_matches'] and error<1e-9 and row['amplitude_error']<1e-9
        rows.append(row);run.log({'checked':len(rows),'reference_error':error})
        print(json.dumps({k:v for k,v in row.items() if k not in ('prefixes','P_hex')}),flush=True)
    payload={'runtime':runtime,'profile':args.profile,'rows':rows,'scope':'diagnostic; no production checkpoint loaded'}
    path=out/'shared/results/07b'/f'{os.environ["LOOP_RUN_ID"]}-runtime-probe.json'
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(payload,indent=2));store.put(path)
    result={'metrics':{'passed_references':sum(r['passed'] for r in rows),'kernel_equal':int(all(r['original_chunked_equal'] and r['final_rng_equal'] for r in rows))},
            'state':{'artifact':str(path.relative_to(out)),'hostname':runtime['hostname'],'profile':args.profile},'cost':0.,'tracking_url':run.url}
    run.finish();(out/'result.json').write_text(json.dumps(result));store.put(out/'result.json')
    assert all(r['original_chunked_equal'] and r['final_rng_equal'] for r in rows),'historical vs chunked mismatch'

if __name__=='__main__':main()
