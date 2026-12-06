"""Remote tests for the HF-to-n27 score bridge; no model inference."""
import json, math, os
from pathlib import Path

def main():
    from sim.n27 import cpu_judge as c
    # Full vocabulary: exp logits = [2,3,5]; A and B carry only half total mass.
    s=c.convert_score(dict(logit_a=math.log(2),logit_b=math.log(3),ab_mass=.5,tokens=17),123)
    assert abs(s['logprob_a']-math.log(.2))<1e-12
    assert abs(s['logprob_b']-math.log(.3))<1e-12
    assert abs(s['logit']-math.log(2/3))<1e-12
    assert s['seed']==123 and not s['cap_hit'] and s['trace_tokens']==0
    assert s['verdict']=='B' and s['ab_mass']==.5
    s=c.convert_score(dict(logit_a=2.,logit_b=2.,ab_mass=.9,tokens=5),0)
    assert s['verdict']=='tie' and abs(math.exp(s['logprob_a'])-.45)<1e-12
    for mass in [0.,-1.,float('nan')]:
        try:c.convert_score(dict(logit_a=0.,logit_b=1.,ab_mass=mass,tokens=2),0)
        except ValueError:pass
        else:raise AssertionError('invalid probability accepted')
    from sim.n27.hf_base import render as legacy_render
    from sim.n27.data import render, load_items
    items=load_items()
    assert len(items)==1763
    for it in [items[0],items[-1]]:
        assert render(it,0,1)==legacy_render(it,0,1)
    from sim.n27.check import tests
    tests()
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    result=dict(metrics=dict(control_pass=1.,label_agreement=1.,dataset_items=len(items),cycle_incidence_27b=None,ml_minus_borda_top1_accuracy_on_cyclic=None),state=dict(scope='CPU score bridge and analytic/data control',exploitability_E0=None,regularized_gap_Etau=None,max_real_eigenvalue=None,oscillation_amplitude=None,cyclic_share_kappa=None),cost=0.,tracking_url='')
    (out/'result.json').write_text(json.dumps(result))
    (out/'progress.jsonl').write_text(json.dumps(dict(fraction=1,metrics=result['metrics']))+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
