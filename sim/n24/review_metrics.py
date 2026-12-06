"""Post-result descriptive audit; run only on compute hosts, no new estimand."""
import json, os, statistics
from collections import Counter
from pathlib import Path

root=Path('sim/n24/read_inputs');out=Path(os.environ['LOOP_RUN_DIR']);report={}
for rid in ['r21140','r21141','r21142','r21143']:
    p=json.loads((root/rid/'per-prompt.json').read_text())
    result=json.loads((root/rid/'result.json').read_text())
    for v in p:
        fate='unresolved'
        if v['policy_amplitude']<1e-4 and v['policy_drift']<1e-4:fate='converged'
        if v['policy_amplitude']>.01 and .8<=v['policy_amplitude_ratio']<=1.25:fate='oscillating'
        assert fate==v['neural_label']
        sp=v['tabular_spectrum'];assert sp['law_qualified']
        if result['config']['sampling']=='onpolicy':
            assert (sp['actual_map_spectral_radius']>1)==(v['tabular_predicted_label']=='unstable')
    r={'configuration':result['config'],'internal_state':{k:v for k,v in result['state'].items() if k!='network_stability'},'strata':{}}
    for stratum in ['cyclic','control']:
        vs=[v for v in p if v['stratum']==stratum]
        d={'n':len(vs)}
        for field in ['neural_label','average_label','tabular_observed_label','tabular_average_label']:
            d[field]=dict(Counter(v[field] for v in vs))
        for field in ['policy_amplitude','average_amplitude','tabular_amplitude','cross_within_ntk_ratio','initial_neural_fixed_point_l1','final_neural_fixed_point_l1']:
            vals=[v[field] for v in vs];d[field]={'min':min(vals),'median':statistics.median(vals),'max':max(vals)}
        r['strata'][stratum]=d
    report[rid]=r
(out/'review-audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
