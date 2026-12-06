"""Remote regression: the last precision node must block closing assembly."""
import datetime
from render97 import gate97, GATE_NODES


def main():
    nodes = {n: {'status': 'done'} for n in set(GATE_NODES) | {'n03','n11','n17','n16i'}}
    nodes['n16i']['status'] = 'running'
    blockers, _ = gate97([], nodes, datetime.datetime.now(datetime.timezone.utc), n24_read=True)
    assert any('n16i:' in b for b in blockers), 'n100 must not publish READY while n16i is running'
    from closing100 import CLOSING_NODES, node_closed
    for n in CLOSING_NODES:
        nodes = {k: {'status': 'done'} for k in GATE_NODES}
        nodes[n] = {'status': 'running', 'failure_rounds': 99, 'summary': 'reader is slow'}
        assert any(n + ':' in b for b in gate97([], nodes, datetime.datetime.now(datetime.timezone.utc), n24_read=True)[0])
        assert not node_closed(n, {'status': 'cancelled'})
        assert node_closed(n, {'status': 'cancelled', 'summary': 'Final with gaps: measured results saved; final reader missing and cannot be repaired.'})
        nodes[n] = {'status': 'done'}
        assert not gate97([], nodes, datetime.datetime.now(datetime.timezone.utc), n24_read=True)[0]
    from watch93 import FOCUS
    assert set(CLOSING_NODES) <= FOCUS
    assert 'n100' not in FOCUS, 'assembly outputs must not trigger themselves'
    print('n100 terminal dependencies, named owner gaps and event coverage passed')

if __name__ == '__main__': main()
