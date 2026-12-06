"""Known-result numerical controls; execute only on a compute host."""
import json, os, time
from pathlib import Path
import numpy as np
from scipy.special import expit
from sim.n16.analysis import matrix_stats, order_matrices

def tests():
    s=np.arange(6.)
    bt=expit(s[:,None]-s[None,:])
    b=matrix_stats(bt)
    assert b['cyclic_share_kappa'] < 1e-20
    assert b['condorcet_winners'] == [5]
    assert b['borda_outside_support'] == 0
    assert np.allclose(b['maximal_lottery'], [0,0,0,0,0,1])
    rps=np.array([[.5,.8,.2],[.2,.5,.8],[.8,.2,.5]])
    r=matrix_stats(rps)
    assert r['no_condorcet'] == 1 and r['intransitive_triads'] == 1
    assert abs(r['cyclic_share_kappa']-1)<1e-12
    assert np.allclose(r['maximal_lottery'], np.ones(3)/3)
    tie=matrix_stats(np.ones((4,4))*.5)
    assert tie['maximal_support_union'] == [0,1,2,3]
    assert tie['weak_condorcet_winners'] == [0,1,2,3]
    assert tie['borda_outside_support'] == 0
    first,second,avg=order_matrices(3,[(0,1,.9,.2),(0,2,.7,.4),(1,2,.6,.3)])
    assert abs(first[0,1]-.9)<1e-12 and abs(second[0,1]-.8)<1e-12
    assert abs(avg[0,1]-.85)<1e-12 and np.allclose(avg+avg.T,1)
    # A Condorcet winner can differ from the Borda winner: preserve this
    # decision-relevant distinction, even without any majority three-cycle.
    p=np.array([[.5,.51,.51],[.49,.5,.99],[.49,.01,.5]])
    st=matrix_stats(p)
    assert st['condorcet_winners']==[0] and st['borda_winners']==[1]
    assert st['borda_outside_support']==1
    assert abs(st['l1_borda_equilibrium_set']-2)<1e-8
    from sim.n16.prepare import outcome, transcript
    assert outcome({'winner':'tie (inconsistent)'})==.5
    conv=[{'role':'user','content':'q1'},{'role':'assistant','content':'a1'},
          {'role':'user','content':'q2'},{'role':'assistant','content':'a2'}]
    assert len(transcript(conv,1))==2 and len(transcript(conv,2))==4
    from sim.n16.run import make_record, summarize
    item={'id':'synthetic','dataset':'mt','turn':1,'models':['a','b','c'],
          'human_votes':[{'i':0,'j':1,'majority':1.}]}
    pairs=[{'i':i,'j':j,'first':{'p_a':float(rps[i,j])},'reverse':{'p_a':float(rps[j,i])}}
           for i,j in [(0,1),(0,2),(1,2)]]
    record=make_record(item,pairs)
    assert record['human_agreements']==[1.] and record['swap_mae']<1e-12
    aggregate=summarize([record],requested=2)
    assert 'label_agreement' not in aggregate and aggregate['human_majority_agreement']==1.
    assert aggregate['share_no_condorcet']==.5
    assert aggregate['share_no_condorcet_upper_bound']==1.
    assert aggregate['share_no_condorcet_complete_case']==1.
    # Additive position offset cancels in paired logits, but generally not
    # in the probability average. This control guards the primary estimand.
    s=np.array([-1.2,-.4,.1,1.5]);bias=1.1
    from sim.n16.analysis import position_views
    rows=[]
    for i in range(4):
        for j in range(i+1,4):
            d1=s[i]-s[j]+bias;d2=s[j]-s[i]+bias
            rows.append({'i':i,'j':j,'first':{'p_a':float(expit(d1)),'logit_a':float(d1),'logit_b':0.},
                         'reverse':{'p_a':float(expit(d2)),'logit_a':float(d2),'logit_b':0.}})
    matrices,logits,fit=position_views(4,rows)
    assert matrix_stats(matrices['logit_average'],logits['logit_average'])['cyclic_share_kappa']<1e-20
    assert matrix_stats(matrices['average'])['cyclic_share_kappa']>1e-7
    assert abs(fit['position_offset']-bias)<1e-12
    assert fit['bt_plus_position_rmse']<1e-12
    return 1.

def main():
    t=time.time(); score=tests(); out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True,parents=True)
    metrics={'control_pass':score,'share_no_condorcet':.5,'share_no_condorcet_single_order':.5}
    (out/'progress.jsonl').write_text(json.dumps({'fraction':1,'metrics':metrics})+'\n')
    (out/'result.json').write_text(json.dumps({'metrics':metrics,'state':{'exploitability_E0':0.,'regularized_gap_Etau':None,'max_real_eigenvalue':None,'oscillation_amplitude':None,'cyclic_share_kappa':.5,'scope':'synthetic BT and RPS controls, not empirical judge predictions'},'cost':0.,'tracking_url':None}))
    print(json.dumps(metrics))
if __name__=='__main__':main()
