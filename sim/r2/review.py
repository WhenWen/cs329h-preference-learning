"""Remote read and numerical consistency audit for r0911."""
import os,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .experiment import write_json,progress,publish
from .graph_experiment import restore,load_data,prepare_groups

def main():
    out=Path(os.environ['LOOP_RUN_DIR']); (out/'results/10').mkdir(parents=True,exist_ok=True)
    prefix='gs://marin-us-central1/kaiyuew/research-loop/rloop-73aae347-r0911'
    progress(out,0,{})
    files=['graph_support','graph_mixtures','graph_points','graph_bootstrap']
    data={}
    for key in files:
        path=f'results/10/{key}.json'
        if not restore(out,path,prefix): raise RuntimeError(f'Missing {path}')
        data[key]=json.loads((out/path).read_text())
    rows=data['graph_points']['rows']; weights=np.array([r['group']['votes'] for r in rows])
    gain=float(np.average([r['heterogeneity_gain'] for r in rows],weights=weights))
    draws=np.array([r['gain'] for r in data['graph_bootstrap']['samples']])
    interval=gain+np.quantile(draws-draws.mean(),[.025,.975])
    report={'gain':gain,'interval':interval,'bootstrap_count':len(draws),'groups':[],
            'mixtures':[{k:v for k,v in row.items() if k!='fit'} | {'iterations':row['fit'].get('iterations'),
              'restart_losses':row['fit'].get('restart_losses')} for row in data['graph_mixtures']['rows']]}
    for row in rows:
        a,b=row['group'],row['pooled_matched']
        assert abs(row['heterogeneity_gain']-(b['kappa_excess']-a['kappa_excess']))<1e-12
        assert abs(a['kappa']-a['triangle_share']-a['harmonic_share'])<1e-8
        assert a['bt_loss_excess']>=-1e-10
        assert a['votes']==b['matched_votes']
        report['groups'].append({'name':row['name'],'family':row['family'],'votes':a['votes'],
              'gain':row['heterogeneity_gain'],'group_excess':a['kappa_excess'],'pooled_excess':b['kappa_excess'],
              'null_mcse':a['kappa_null_mcse'],'matched_mcse':b['matched_kappa_mcse']})
    df,models,_=load_data(out,SimpleNamespace(cache_prefix=prefix))
    report['language_labels']=df.groupby(['release','language']).size().to_dict()
    report['language_labels']={str(k):v for k,v in report['language_labels'].items()}
    # Assess the decision-relevant alias issue without fitting new effects.
    aliases={'English':'en','Chinese':'zh','Russian':'ru','Polish':'pl','Spanish':'es','French':'fr',
             'German':'de','Portuguese':'pt','Japanese':'ja','Korean':'ko','Italian':'it','Arabic':'ar'}
    df.language=df.language.replace(aliases)
    support,_=prepare_groups(df,models)
    report['canonical_language_support']=[r for r in support if r['family']=='language']
    write_json(out/'results/10/review.json',report); manifest=publish(out)
    write_json(out/'result.json',{'metrics':{'audit_pass':1,'heterogeneity_gain':gain},
              'state':{'review':report,'artifacts':manifest},'cost':0.,'tracking_url':''})
    progress(out,1,{'audit_pass':1})

if __name__=='__main__': main()
