from rescore93 import audit,judge_bounds,verdict
from pathlib import Path

def main():
    q=dict(node='n04',id='p04a',metric='label_agreement',op='>=',value=.98,agg='min')
    c={'by_node':[dict(node='n04',strict_matches=3982,cells=4050)]}
    old=[dict(node='n04',id='p04a',held=False,measured=.933)]
    r=audit([q],[],{'n04':{'status':'done'}},c,old,Path('/nonexistent'))[0]
    assert r['verdict']=='held' and r['transition']=='failed -> held'
    r=audit([q],[],{'n04':{'status':'running'}},c,old,Path('/nonexistent'))[0]
    assert r['verdict']=='pending' # no successful completed-subset inference
    assert verdict([.07,.15],dict(op='>=',value=.05))=='held'
    assert verdict([.01,.15],dict(op='>=',value=.05))=='pending'
    b,g=judge_bounds({'summary':[]},'x','y');assert b==[0,1] and len(g)==8
    # A legacy metric without a unit is not inherited, even when an owner is done.
    q.update(node='unknown',id='missing')
    r=audit([q],[],{'unknown':{'status':'done'}},c,[],Path('/nonexistent'))[0]
    assert r['verdict']=='pending' and r['measured'] is None
    print('n93 scoring-unit regression checks passed')

if __name__=='__main__':main()
