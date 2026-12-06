"""Remote-only regression checks; no scientific computation on agent host."""
from readiness import REQUIRED_BLOCKS, readiness
from render93 import rule_n16b, latest, safe_counts, rule_n04, rule_n06, rule_lower_upper

def main():
    all_final = [{'block': b, 'final': True} for b in REQUIRED_BLOCKS]
    assert readiness(all_final, {}, []) == []
    assert readiness([s for s in all_final if s['block'] != 'R8'], {}, [])
    assert readiness(all_final, {'n16d': {'status':'running'}}, ['n16d'])
    assert readiness([dict(s, final=False) if s['block']=='7' else s for s in all_final], {}, [])
    # Reproduce audited n16b strict denominator and unresolved count, without pooling static judges.
    assert rule_n16b({'n_small':153148,'n_agree':121183,'n_unresolved':31938}) == (153148,121183,121210,121183)
    assert safe_counts((625,584,582,584)) == (625,584,None,None,True)
    assert safe_counts((10,8,9,8)) == (10,8,9,8,False)
    rows=[dict(node='n01',arm='one',status='done',flags=[]),dict(node='n01',arm='one',status='running',flags=[])]
    assert latest(rows,'n01') == []
    assert rule_lower_upper('label_agreement','label_agreement_upper','trajectory_count')({'label_agreement':.9912,'label_agreement_upper':1.,'trajectory_count':1250}) == (1250,1239,1239,1239)
    assert rule_n04({'cells':75,'strict_cells':73,'label_agreement_all_cells':73/75,'unresolved_trajectories':0}) == (75,73,73,73)
    assert rule_n06({'n_cells':2088,'n_cells_timeout':66,'label_agreement':.9987486965589155}) is None
    rows=[dict(node='n17',arm='n17-uf-equal-r0',status='done',flags=[]),dict(node='n17',arm='n17-uf-equal-r1',status='done',flags=[])]
    assert len(latest(rows,'n17'))==2  # different --dyn-ranks, not repeated seeds
    from pathlib import Path
    from cell_audit93 import counts
    audited = counts(Path(__file__).parent/'inputs/cells')
    assert len(audited) == 19
    assert audited['r0681'][0] == 125
    assert audited['r0508'][0] > 0
    print('n93 readiness, replacement and denominator regression checks passed')

if __name__ == '__main__': main()
