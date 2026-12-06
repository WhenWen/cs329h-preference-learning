"""Host-only reader integrity check; fixtures never become scientific artifacts."""
import contextlib,io,json,os,sys,tempfile
from pathlib import Path
from sim.n24 import read

def main():
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    original_args=sys.argv[:];original_out=os.environ['LOOP_RUN_DIR']
    with tempfile.TemporaryDirectory(prefix='n24-reader-fixture-') as td:
        base=Path(td);control=base/'control';control.mkdir()
        ctrl={'metrics':{'control_target_l1':0.},'config':{'control':True,'source_hash':'fixture'}}
        (control/'result.json').write_text(json.dumps(ctrl))
        argv=['reader','--control',str(control)]
        for i,(key,count) in enumerate(zip(['ipo-onpolicy','ipo-average','dpo-onpolicy','dpo-average'],[34,51,0,68])):
            path=base/key;path.mkdir();argv+=['--'+key,str(path)];alg,sampler=key.split('-')
            prompts=[{'id':str(j),'judge':'fixture','stratum':'cyclic' if j<18 else 'control','agreement':j<count,'neural_label':'converged' if j<count else 'unresolved','tabular_predicted_label':'stable','cross_within_ntk_ratio':1.,'policy_amplitude':.01,'average_amplitude':.001,'tabular_amplitude':.01} for j in range(68)]
            if i==0:prompts[0].update(neural_label='oscillating',tabular_predicted_label='unstable')
            metrics={'panel_size':68,'neural_tabular_label_agreement':count/68,'cyclic_label_agreement':min(count,18)/18,'control_label_agreement':max(0,count-18)/50,'unresolved_share':1-count/68,'average_convergence_share':1.}
            state={k:float(i) for k in ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa']}
            state.update(network_stability={'onpolicy_spectral_radius':.5,'average_slow_max_real_eigenvalue':-1.},network_global_predicted_label='stable')
            result={'metrics':metrics,'state':state,'tracking_url':'fixture-only','config':{'algorithm':alg,'sampling':sampler,'control':False,'check':False,'steps':2000,'seed':0,'source_hash':'fixture'}}
            (path/'result.json').write_text(json.dumps(result));(path/'per-prompt.json').write_text(json.dumps(prompts))
        def invoke(dest):
            sys.argv=argv;os.environ['LOOP_RUN_DIR']=str(base/dest)
            with contextlib.redirect_stdout(io.StringIO()):read.main()
        invoke('success');r=json.loads((base/'success/result.json').read_text())
        assert r['metrics']['neural_tabular_label_agreement']==1. and r['metrics']['panel_size']==68
        assert r['state']['oscillation_amplitude']==3.
        assert r['configurations'][0]['neural_tabular_label_agreement']==.5
        assert r['configurations'][0]['neural_policy_oscillation_share']==1/68
        assert r['configurations'][0]['cyclic_neural_oscillation_share']==1/18
        assert all(v['weak_coupling_prompts']==0 and v['weak_coupling_agreement'] is None for v in r['configurations'])
        ctrl['metrics']['control_target_l1']=.01;(control/'result.json').write_text(json.dumps(ctrl))
        try:invoke('bad-control')
        except RuntimeError:pass
        else:raise AssertionError('Reader accepted a failed control')
        ctrl['metrics']['control_target_l1']=0.;(control/'result.json').write_text(json.dumps(ctrl))
        p=base/'ipo-onpolicy/per-prompt.json';rows=json.loads(p.read_text());rows[0]['neural_label']='unresolved';p.write_text(json.dumps(rows))
        try:invoke('forged-agreement')
        except AssertionError:pass
        else:raise AssertionError('Reader accepted a forged agreement flag')
        assert not (base/'bad-control/result.json').exists() and not (base/'forged-agreement/result.json').exists()
    sys.argv=original_args;os.environ['LOOP_RUN_DIR']=original_out
    metrics={'reader_integrity_check_pass':1.,'failed_control_rejected':1.,'inconsistent_agreement_rejected':1.,'prompt_unit_and_max_check_pass':1.,'neural_tabular_label_agreement':None,'label_agreement':None}
    (out/'result.json').write_text(json.dumps({'metrics':metrics,'state':{'scope':'Reader integrity only; synthetic temporary fixtures; no neural outcome'},'cost':0.,'tracking_url':None},indent=2))
    (out/'progress.jsonl').write_text(json.dumps({'fraction':1,'metrics':metrics})+'\n');print(json.dumps(metrics))

if __name__=='__main__':main()
