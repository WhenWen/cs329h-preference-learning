"""Remote numerical qualification; test the scientific contract, not file layout."""
import json
import os
from pathlib import Path
import numpy as np
from sim.n15 import compare as old
try:
    from sim.n15b.run import Method
except ImportError:
    Method = old.Method


def main():
    P = old.f2_matrix(.05, .2, .45)
    calls = []
    def signal(p):
        calls.append(1)
        return (P-.5) @ p
    m = Method('omwu', signal, .1, np.full(3,-np.log(3)), .2)
    z = m.init(np.array([.2,-.1,-.1]))
    z = m.step(z, 0)
    assert len(calls) == m.qps, f'OMWU makes {len(calls)} calls but counts {m.qps}'
    z2 = m.step(z, 1)
    assert len(calls) == 3, 'OMWU must reuse the previous auxiliary-policy signal'
    reference = old.Method('omwu', lambda p: (P-.5)@p, .1, np.full(3,-np.log(3)), .2)
    assert np.allclose(z2,reference.step(z,1),atol=1e-14)
    from sim.n15b.run import qualify
    metrics, state = qualify()
    out = Path(os.environ['LOOP_RUN_DIR'])
    (out/'result.json').write_text(json.dumps(dict(metrics=metrics,state=state,cost=0,tracking_url='')))
    (out/'progress.jsonl').write_text(json.dumps(dict(fraction=1,metrics=metrics))+'\n')

if __name__ == '__main__':
    main()
