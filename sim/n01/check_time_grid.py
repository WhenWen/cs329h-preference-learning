"""Remote regression: reproduce endpoint overshoot and repair one failed cell."""
import json
from pathlib import Path
import numpy as np
from sim.n01.experiment import observation_times,trajectory,Store


def main():
    store=Store()
    store.progress(0.,{})
    horizon=11394.287866138488
    old_last=.8*horizon+.2*horizon
    assert old_last>horizon, (old_last,horizon)
    for t in np.geomspace(100.,1e6,10000):
        times=observation_times(float(t),np.random.default_rng(0))
        assert times[-1]==t and times[0]==.8*t
        assert np.all(times>=0) and np.all(times<=t) and np.all(np.diff(times)>0)
    task=(3,.05,.05,0.03162277660168379,.25,.001)
    row=trajectory(task)
    assert row['solver_success'],row
    assert row['label']=='converged',row
    target=store.root/'shared/results/block1'/f'time_grid_regression_{store.run}.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(dict(old_endpoint=old_last,horizon=horizon,repaired_row=row),indent=2))
    store.put(target)
    metrics=dict(time_grid_regression_pass=1.,tested_horizons=10000,
                 repaired_cell_success=1.,label_agreement=float(row['label_match']),
                 jacobian_agreement=float(row['jacobian_match']))
    store.progress(1.,metrics)
    store.result(metrics,{k:row[k] for k in ['exploitability_E0','regularized_gap_Etau','max_real_eigenvalue','oscillation_amplitude','cyclic_share_kappa']})


if __name__=='__main__':main()
