"""Select and qualify n24's real-input panel on a CPU host."""
import hashlib,json,os,time
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sim.n24.numerics import fixed,map_jac
from sim.n24.test_numerics import run

D=Path('sim/n24/data')
def main():
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    def progress(f,m):
        with (out/'progress.jsonl').open('a') as h:h.write(json.dumps({'fraction':f,'metrics':m})+'\n')
    progress(0,{})
    control=run();progress(.01,control)
    sources=json.loads((D/'sources.json').read_text())
    sel=json.loads((D/'selection.json').read_text())
    assert sel['source_sha256']==hashlib.sha256((D/'sources.json').read_bytes()).hexdigest()
    text_raw=(D/'items.json').read_bytes();text_hash=hashlib.sha256(text_raw).hexdigest()
    texts={r['id']:r for r in json.loads(text_raw)['items']}
    selected=[];seen=set()
    # Ranking is fixed before observing n24 numerical or neural outcomes.
    for stratum,candidates in [('cyclic',[r for r in sel['selected'] if r['cycle']]),('control',[r for r in sel['all'] if not r['cycle']])]:
        count=0
        for info in sorted(candidates,key=lambda r:(-r['cyclic_share_kappa'],r['id'],r['judge'])):
            if info['id'] in seen:continue
            r=sources[info['index']];t=texts[r['id']]
            assert r['manifest_sha256']==text_hash,(r['id'],'text hash')
            assert r['models']==t['models'],(r['id'],'answer order')
            selected.append({'info':info,'stratum':stratum,'source':r,'text':t})
            seen.add(info['id']);count+=1
            if count==50:break
        if count!=50:raise RuntimeError(f'Only {count} unique {stratum} prompts available')
    panel=[];failures=[];start=time.monotonic()
    for i,item in enumerate(selected):
        P=np.array(item['source']['matrices']['logit_average']);configs={}
        for alg in ['ipo','dpo']:
            trials=[]
            for tau in np.logspace(0,-3,13):
                try:
                    x,res=fixed(P,float(tau),alg)
                    if softmax(x).min()<1e-7:continue
                    J=map_jac(P,float(tau),alg,x)
                    eig=np.linalg.eigvals(J);radius=float(max(abs(eig)))
                    v={'tau':float(tau),'x_star':x.tolist(),'residual':res,'map_spectral_radius':radius,'max_real_eigenvalue':float(max(eig.real))}
                    trials.append(v)
                    if item['stratum']=='cyclic' and radius>1.1:break
                    if item['stratum']=='control' and radius<.95:break
                except (RuntimeError,ValueError,np.linalg.LinAlgError):continue
            good=[r for r in trials if (r['map_spectral_radius']>1.1 if item['stratum']=='cyclic' else r['map_spectral_radius']<.95)]
            if not good:failures.append({'id':item['info']['id'],'judge':item['info']['judge'],'algorithm':alg,'stratum':item['stratum'],'trials':trials})
            else:configs[alg]=good[0]
        panel.append({'id':item['info']['id'],'judge':item['info']['judge'],'stratum':item['stratum'],'source_run':item['source']['source_run'],'source_index':item['info']['index'],'cyclic_share_kappa':item['info']['cyclic_share_kappa'],'P':P.tolist(),'models':item['text']['models'],'instruction':item['text']['instruction'],'responses':item['text']['responses'],'configs':configs})
        progress(.01+.98*(i+1)/100,{'qualified_prompts':sum(len(r['configs'])==2 for r in panel),'failures':len(failures)})
        if time.monotonic()-start>1050:raise RuntimeError('Qualification exceeds 20-minute shard budget')
    manifest={'source_sha256':sel['source_sha256'],'text_sha256':text_hash,'panel':panel,'failures':failures}
    (out/'panel.json').write_text(json.dumps(manifest,indent=2))
    metrics={**control,'qualification_pass':int(not failures),'qualified_prompts':sum(len(r['configs'])==2 for r in panel),'neural_tabular_label_agreement':None,'label_agreement':None}
    state={k:None for k in ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude']}
    state['cyclic_share_kappa']=float(np.mean([r['cyclic_share_kappa'] for r in panel]))
    state['qualification_failures']=failures
    (out/'result.json').write_text(json.dumps({'metrics':metrics,'state':state,'cost':0.0,'tracking_url':None},indent=2))
    progress(1,metrics);print(json.dumps(metrics),flush=True)
    if failures:raise RuntimeError(f'{len(failures)} frozen prompt/algorithm cases lack the required qualified temperature; do not launch neural arms')
if __name__=='__main__':main()
