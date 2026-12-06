"""CPU-only tests for explicit revision-102 delivery authorization."""
from delivery100 import finalize_status


def main():
    status=[{'block':str(i),'final':True,'limitation':None} for i in range(1,13)]
    status += [{'block':n,'final':True,'limitation':None} for n in ['R5','R6','R7','R8']]
    for r in status:
        if r['block'] in ['3','11','R6']:r['final']=False
    evidence={'revision':102,'authorized_nodes':['n03','n11','n17','n16i'],
              'named_arms':{n:{'id':n,'status':'running'} for n in ['r0346','r0576','r7569','r7608','r7850','r13455','r13538']}}
    rows, blockers=finalize_status(status,['block 3 is not final','block 11 is not final','block R6 is not final','n03: running','n11: running','n17: running','n16i: running'],evidence)
    assert all(r['final'] for r in rows) and not blockers
    assert all(r['delivery_basis']=='measured results with named gaps' for r in rows if r['block'] in ['3','11','R6'])
    assert status[2]['final'] is False, 'source status must remain unchanged'
    assert finalize_status(status,['n27: running','block 7 lacks measured source rows'],evidence)[1]==['n27: running','block 7 lacks measured source rows']
    evidence['named_arms'].pop('r7850')
    try:finalize_status(status,[],evidence)
    except ValueError:pass
    else:raise AssertionError('omitted required gap accepted')
    print('Revision-102 delivery authorization, missing-arm disclosure and unrelated-blocker checks passed')

if __name__=='__main__':main()
