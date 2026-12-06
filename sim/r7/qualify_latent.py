"""Qualify held-out agreement graphs; never fabricate unsupported contrasts."""
import json
import os
from pathlib import Path
import numpy as np
from . import latent as L, stats as S

def main():
    out=Path(os.environ['LOOP_RUN_DIR']); rows=[]
    for dataset in ['summarize','axis','multipref','prism']:
        df,source=L.load(dataset); tr,te,split=L.split_contexts(df,0,4)
        for rep in (['model-pair'] if dataset=='prism' else ['exact','model-pair']):
            for k in [2,3,4,5]:
                try:
                    labels,audit=L.spectral(tr,k,rep,0)
                    test=te[te.annotator.isin(labels)].copy(); test['latent']=test.annotator.map(labels)
                    items,edges,edge,cell=S.encode(test); E=len(edges)
                    code=test.latent.to_numpy()*E*3+edge*3+cell
                    counts=np.bincount(code,minlength=k*E*3).reshape(k,E,3)
                    support,groups=S.build_groups(edges,items,counts,25,list(range(k)))
                    row={'dataset':dataset,'representation':rep,'k':k,'supported':len(groups),
                         'audit':audit,'train_votes':len(tr),'test_votes':len(test),'support':support}
                except ValueError as e: row={'dataset':dataset,'representation':rep,'k':k,'error':str(e),'supported':0}
                rows.append(row); print(json.dumps(L.clean(row)),flush=True)
                (out/'progress.jsonl').open('a').write(json.dumps({'fraction':len(rows)/28,'metrics':{'qualified':sum(r['supported']>=2 for r in rows)}})+'\n')
    L.write(out/'qualification.json',rows)
    L.write(out/'result.json',{'metrics':{'qualified_cells':sum(r['supported']>=2 for r in rows)},'state':{},'cost':0,'tracking_url':None})
if __name__=='__main__': main()
