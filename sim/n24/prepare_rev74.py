"""Planner-authorized eligible-panel revision; numerical work on CPU hosts."""
import json,os,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.special import softmax
from sim.n24.numerics import fixed,map_jac
from sim.n24.test_numerics import run
from sim.n16c import core
D=Path('sim/n24/data')

def qualify(item):
    P=np.array(item['P']);configs={};trials={}
    if np.any(P<=0) or np.any(P>=1):return {**item,'configs':{},'rejected':'noninterior preference matrix'}
    for alg in ['ipo','dpo']:
        rows=[]
        for tau in np.logspace(0,-3,13):
            try:
                x,res=fixed(P,float(tau),alg);p=softmax(x)
                if p.min()<1e-7:
                    rows.append({'tau':float(tau),'rejected':'fixed_point_min_probability','min_probability':float(p.min())});continue
                for b in [.5,1.]:
                    eig=np.linalg.eigvals(map_jac(P,float(tau),alg,x,b));radius=float(max(abs(eig)))
                    v={'tau':float(tau),'b':b,'x_star':x.tolist(),'residual':res,'map_spectral_radius':radius,'max_real_eigenvalue':float(max(eig.real)),'min_probability':float(p.min())}
                    rows.append(v)
                    if radius>1.1:configs[alg]=v;break
                if alg in configs:break
            except (RuntimeError,ValueError,np.linalg.LinAlgError) as e:rows.append({'tau':float(tau),'rejected':str(e)})
        trials[alg]=rows
    return {**item,'configs':configs,'qualification_trials':trials}

def main():
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    def progress(f,m):
        with (out/'progress.jsonl').open('a') as h:h.write(json.dumps({'fraction':f,'metrics':m})+'\n')
    control=run();progress(0,control)
    original=json.loads((D/'panel_original.json').read_text());controls=[r for r in original['panel'] if r['stratum']=='control'];assert len(controls)==50
    excluded={r['id'] for r in controls};texts={r['id']:r for r in json.loads((D/'items.json').read_text())['items']}
    sources=json.loads((D/'sources.json').read_text());sel=json.loads((D/'selection.json').read_text());candidates=[]
    for r in sel['selected']:
        if not r['cycle'] or r['id'] in excluded:continue
        s=sources[r['index']];t=texts[r['id']];assert t['models']==s['models']
        candidates.append({'id':r['id'],'judge':r['judge'],'stratum':'cyclic','source_run':r['source_run'],'cyclic_share_kappa':r['cyclic_share_kappa'],'P':s['matrices']['logit_average'],'models':t['models'],'instruction':t['instruction'],'responses':t['responses']})
    items,sha=core.load();seen=set()
    for mode in ['all','mt','q35']:
        for c in core.candidates(items,mode):
            label=f"n16c:{c['kind']}:{c['group']}:{c['rule']}";key=(c['id'],label)
            if c['id'] in excluded or key in seen or not c['cycle']:continue
            seen.add(key);t=texts[c['id']];assert t['models']==c['models']
            candidates.append({'id':c['id'],'judge':label,'stratum':'cyclic','source_run':'+'.join(c['runs']),'source_sha256':sha,'cyclic_share_kappa':float(c['cyclic_share_kappa']),'P':c['P'].tolist(),'models':t['models'],'instruction':t['instruction'],'responses':t['responses']})
    qualified=[];allrows=[];start=time.monotonic()
    with ProcessPoolExecutor(max_workers=8) as pool:
        fs=[pool.submit(qualify,c) for c in candidates]
        for f in as_completed(fs):
            row=f.result();allrows.append(row)
            if len(row['configs'])==2:qualified.append(row)
            progress(.95*len(allrows)/len(candidates),{'candidates_done':len(allrows),'eligible_matrices':len(qualified)})
    selected=[];ids=set()
    for r in sorted(qualified,key=lambda r:(-r['cyclic_share_kappa'],r['id'],r['judge'])):
        if r['id'] in ids:continue
        ids.add(r['id']);selected.append(r)
        if len(selected)==50:break
    for r in controls:
        for c in r['configs'].values():c['b']=.5
    panel=selected+controls
    result={'panel':panel,'failures':[],'candidate_results':allrows,'revision':'planner-rev74','original_panel_size':100,'cyclic_count':len(selected),'control_count':50,'n16c_snapshot_sha256':sha}
    (out/'panel.json').write_text(json.dumps(result,indent=1))
    metrics={**control,'qualification_pass':int(len(selected)>=18),'cyclic_prompts':len(selected),'control_prompts':50,'panel_size':len(panel),'eligible_matrices':len(qualified),'candidates':len(candidates),'neural_tabular_label_agreement':None}
    (out/'result.json').write_text(json.dumps({'metrics':metrics,'state':{'cyclic_share_kappa':float(np.mean([r['cyclic_share_kappa'] for r in panel])),'exploitability_E0':None,'regularized_gap_Etau':None,'max_real_eigenvalue':None,'oscillation_amplitude':None},'cost':0,'tracking_url':None},indent=2));progress(1,metrics)
    if len(selected)<18:raise RuntimeError('Fewer than the planner-required 18 qualified cyclic prompts')
if __name__=='__main__':main()
