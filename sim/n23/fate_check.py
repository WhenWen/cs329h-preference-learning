"""Classification contracts; run on compute hosts."""
import json,os,time
from pathlib import Path

def main():
    from sim.n23.fate import classify
    start=time.monotonic();out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    cases=[
      ({'resolved':True,'agree':True,'label':'local_growth'},'agreeing_resolved'),
      ({'resolved':True,'agree':False,'label':'converged'},'disagreeing_resolved'),
      ({'resolved':False,'agree':False,'label':'unresolved','oscillation_amplitude':0.,'theory':'stable'},'unresolved'),
      ({'resolved':False,'agree':False,'p_end':[1e-15,1-1e-15],'lam':1.,'alpha':1.,'tau':.1,'final_deviation':1.,'oscillation_amplitude':0.},'unresolved'),
      ({'resolved':False,'agree':False,'kind':'finite_average','checkpoints':[{'t':1e3,'l1_m_dBT':.1},{'t':1e4,'l1_m_dBT':.01},{'t':1e5,'l1_m_dBT':.001}]},'unresolved'),
      ({'resolved':False,'agree':False,'theory':'stable','oscillation_amplitude':.1},'unresolved'),
    ]
    for i,(row,want) in enumerate(cases):
        got=classify(row)
        assert got['category']==want,(row,got,want)
        assert not got['certified_theory_miss'] and not got['certified_coexistence']
        assert got['mechanism']==('undiagnosed' if want=='disagreeing_resolved' else None)
        with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(dict(fraction=(i+1)/len(cases),metrics=dict(checks=i+1)))+'\n')
    (out/'result.json').write_text(json.dumps(dict(metrics=dict(control_pass=1,checks=len(cases)),state={},cost=(time.monotonic()-start)/3600,tracking_url='')))
if __name__=='__main__':main()
