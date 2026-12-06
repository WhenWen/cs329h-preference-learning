"""Run on compute hosts only: scientific denominator and source-selection regressions."""
import json
from render99 import breakdown, INPUT
from render97 import final_read, gate97, GATE_NODES
import datetime

def main():
    rows = [dict(theory='stable', observed='converged', start='small', cells=3),
            dict(theory='unstable', observed='local_growth', start='small', cells=2),
            dict(theory='sign-unresolved', observed='converged', start='small', cells=1),
            dict(theory='stable', observed='unresolved', start='small', cells=4)]
    g = breakdown(rows)['small']
    assert list(g.values()) == [3, 2, 0, 5], g
    # A new fate spelling must fail closed until its certification is understood.
    try:
        breakdown([dict(theory='unstable', observed='limit_cycle', start='small', cells=1)])
    except ValueError:
        pass
    else:
        raise AssertionError('uncertified nonlinear label silently accepted')
    def row(rid, arm, status='done', flags=()):
        return dict(id=rid, node='n22', arm=arm, status=status, flags=flags)
    rr = [row('r24238', 'n22-final-read-q0086'), row('r99999', 'n22-bootstrap-shard')]
    assert final_read(rr, 'n22')['id'] == 'r24238'
    assert final_read([row('r24238', 'n22-final-read-q0086', flags=['bad'])], 'n22') is None
    assert final_read([row('r24238', 'n22-final-read-q0086', status='running')], 'n22') is None
    nodes = {n:dict(status='done') for n in GATE_NODES}
    blockers, _ = gate97(['block 3 is not final'], nodes, datetime.datetime.now(datetime.timezone.utc), n24_read=True)
    assert 'block 3 is not final' in blockers
    saved = breakdown(json.loads((INPUT/'n23-label-counts.json').read_text()))
    assert list(saved['small'].values()) == [716803,23050,0,102097], saved
    assert list(saved['large'].values()) == [658660,0,0,183290], saved
    print('n99 source selection, fail-closed classification, and denominator checks passed')

if __name__ == '__main__':
    main()
