"""CPU-host regressions for the n96 additions (synthetic rows; no campaign data, no jobs)."""
import json, os, pathlib, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render96 as R
from publish93 import scrub_invalid


def main():
    def row(i, arm, node, cmd, m, status='done'):
        return dict(id=f'r{i}', arm=arm, node=node, command=cmd, metrics=m, status=status, flags=[], state_variables={})
    think = 'bash sim/n16g/think.sh --judge Qwen/Qwen3.5-9B --dataset mt --start {} --count 80 --seed 0'
    off = 'bash sim/n16g/run.sh gpu --judge Qwen/Qwen3.5-9B --dataset mt --start {} --count 80 --dtype bfloat16'
    cpu = 'READ_NOW=1 bash sim/n16g/run.sh cpu --judge Qwen/Qwen3.5-9B --dataset mt --start 0 --count 160 --dtype float32'
    rows = [row(1, 'n16g-think-q35-9b-mt-000', 'n16g', think.format(0), dict(items=80, share_no_condorcet=0.1, human_majority_agreement=.5, human_pairs=10)),
            row(2, 'n16g-think-q35-9b-mt-001', 'n16g', think.format(80), dict(items=80, share_no_condorcet=0.3, human_majority_agreement=1., human_pairs=30)),
            # A later retry of the same start replaces the earlier shard; a failed one never counts.
            row(3, 'n16g-think-q35-9b-retry-mt-000', 'n16g', think.format(80), dict(items=80, share_no_condorcet=0.2, human_majority_agreement=1., human_pairs=30)),
            row(4, 'n16g-think-q35-9b-mt-002', 'n16g', think.format(0), dict(items=80, share_no_condorcet=0.9), status='failed'),
            row(5, 'n16g-q35-9b-h100-mt-000', 'n16g', off.format(0), dict(items=80, share_no_condorcet=0.0)),
            row(6, 'n16g-q35-9b-cpufp32-mt-000', 'n16g', cpu, dict(items=160, share_no_condorcet=0.05)),
            row(7, 'n16g-think-check-dense-q35', 'n16g', think.format(0), dict(items=1, share_no_condorcet=1.0)),
            row(8, 'j0460-avgfloor-r0-quick', 'agent-j0460', 'x', {'avg_n': 10, 'avg_converged_share': .2, 'avg_oscillating': 5, 'avgfl0.5_n': 10, 'avgfl0.5_converged_share': .9}),
            row(9, 'j0460-avgfloor-r4-quick', 'agent-j0460', 'x', {'avg_n': 30, 'avg_converged_share': .1, 'avg_oscillating': 20, 'avgfl0.5_n': 30, 'avgfl0.5_converged_share': .5}),
            row(10, 'j0460-avgfloor-smoke', 'agent-j0460', 'x', {'avg_n': 4, 'avg_converged_share': 1.}),
            row(11, 'j0460-mixture2-r0-quick', 'agent-j0460', 'x', {'avg_n': 50, 'avg_reached_1e7': 48, 'avg_p_l1_lt_1e-3': .4375}),  # r15396: no converged share
            row(12743, 'n17b-recovery-b0000', 'agent-j0422', 'x', {}),
            row(12714, 'n17b-recovery-preflight', 'n17b', 'x', {})]
    lad = {(r['condition'], r['dataset']): r for r in R.ladder(rows)}
    t = lad[('thinking on (vLLM)', 'mt')]
    assert t['items'] == 160 and t['complete'] and t['runs'] == ['r1', 'r3'], t
    assert abs(t['share_no_condorcet'] - 0.15) < 1e-12, 'item-weighted pool of unique shards'
    assert abs(t['human_majority_agreement'] - (5 + 30) / 40) < 1e-12, 'human agreement is weighted by human pairs'
    assert lad[('thinking off (H100, bfloat16)', 'mt')]['complete'] is False
    assert lad[('thinking off (CPU, float32)', 'mt')]['share_no_condorcet'] == 0.05
    assert len(lad) == 3, 'controls/checks are not ladder rows'
    av = {r['variant']: r for r in R.avgfloor(rows)}
    assert av['avg']['converged'] == 5 and av['avg']['trajectories'] == 40 and av['avg']['oscillating'] == 25
    assert av['avgfl0.5']['converged'] == 24 and av['avgfl0.5']['shards'] == 2
    assert all(r['family'] != 'j0460-mixture2' for r in R.avgfloor(rows)), 'a family without converged shares has no avgfloor row (r15411)'
    invalid = {r['id'] for r in rows if R.is_invalid(r)}
    assert invalid == {'r12743', 'r12714'}
    with tempfile.TemporaryDirectory() as tmp:
        d = pathlib.Path(tmp)
        (d / 'block-R6-arms.json').write_text(json.dumps([{'run': 'r12714', 'arm': 'n17b-recovery-preflight'}, {'run': 'r2210', 'arm': 'n17-x'}]))
        (d / 'n93-predictions.json').write_text(json.dumps({'runs': 'r12743'}))
        (d / 'node_status.json').write_text(json.dumps({'n17b': 'cites r12743 in a correction'}))
        removed, hits = R.scrub_tables(d, invalid)
        assert removed == {'block-R6-arms.json': ['r12714']}
        assert json.loads((d / 'block-R6-arms.json').read_text()) == [{'run': 'r2210', 'arm': 'n17-x'}]
        assert list(hits) == ['n93-predictions.json'], hits
    text = 'a\n**RETRACTED numerical warning (j0458: wrong-temperature recovery; no scientific inference):** r12743 reports 5 agreeing.\nb\n'
    out = scrub_invalid(text)
    assert 'r12743' not in out and '5 agreeing' not in out and out.startswith('a\n**Removed (n96):**') and out.endswith('b\n')
    assert scrub_invalid(out) == out, 'idempotent'
    from snapshot import slim
    r = slim({'id': 'r1', 'metrics': {'a': 1}, 'state_variables': {'cyclic_share_kappa': .2, 'blob': list(range(20000))}})
    assert r['state_variables'] == {'cyclic_share_kappa': .2, '_assembly_dropped_large_keys': ['blob']} and r['metrics'] == {'a': 1}
    # q0065 target-vs-stability: synthetic rows, then the real r15397 shard against its own ledger metrics.
    import gzip, shutil
    with tempfile.TemporaryDirectory() as tmp:
        d = pathlib.Path(tmp); (d / 'avgfloor').mkdir(); (d / 'mixture').mkdir()
        af = [dict(remedy='avg', converged=True, regularized_gap_Etau=0.0), dict(remedy='avg', converged=False, regularized_gap_Etau=0.5),
              dict(remedy='avgfl0.5', converged=True, regularized_gap_Etau=0.2), dict(remedy='avgfl0.5', converged=True, regularized_gap_Etau=0.005)]
        (d / 'avgfloor' / 'r1.jsonl.gz').write_bytes(gzip.compress('\n'.join(map(json.dumps, af)).encode()))
        k = dict(rank=0, tau_index=1, alpha_index=2)
        mx = [dict(k, start='a', remedy='avg', **{'l1m_1e+07': 1e-3, 'l1p_1e+07': 1., 'Etm_1e+07': 1e-3, 'Etp_1e+07': .3}),
              dict(k, start='b', remedy='avg', **{'l1m_1e+07': None}),
              dict(k, start='a', remedy='avgfl0.5', **{'l1m_1e+07': 1e-4, 'l1p_1e+07': 1e-4, 'Etm_1e+07': .1, 'Etp_1e+07': .1}),
              dict(k, start='b', remedy='avgfl0.5', **{'l1m_1e+07': 1e-4, 'l1p_1e+07': 1e-4, 'Etm_1e+07': .1, 'Etp_1e+07': .1})]
        (d / 'mixture' / 'r2.jsonl.gz').write_bytes(gzip.compress('\n'.join(map(json.dumps, mx)).encode()))
        tv = R.target_vs_stability(d)
        a = {r['variant']: r for r in tv['avgfloor']}
        assert a['avg']['stabilized'] == 1 and a['avg']['recovered_target'] == 1, 'E_tau = 0 counts as recovered'
        assert a['avgfl0.5']['stabilized_share'] == 1. and a['avgfl0.5']['recovered_target_share'] == .5
        m = {r['variant']: r for r in tv['mixture']}
        assert m['avg']['reached_1e7'] == 1 and m['avg']['m_recovered_target_share'] == 1. and m['avg']['p_stabilized_share'] == 0.
        assert m['avgfl0.5']['m_stabilized_share'] == 1. and m['avgfl0.5']['m_recovered_target_share'] == 0.
        assert {r['variant']: r['trajectories'] for r in tv['mixture_paired']} == {'avg': 1, 'avgfl0.5': 1}
        assert '| avgfl0.5 |' in '\n'.join(R.target_md(tv))
    real = R.INPUT / 'j0460_rows' / 'mixture' / 'r15397.jsonl.gz'
    with tempfile.TemporaryDirectory() as tmp:
        d = pathlib.Path(tmp); (d / 'mixture').mkdir(); (d / 'avgfloor').mkdir(); shutil.copy(real, d / 'mixture')
        m = {r['variant']: r for r in R.target_vs_stability(d)['mixture']}
        # Ledger metrics of r15397 (q0065 cites 86.8% -> 96.6% and median E_tau(m) 0.00081 -> 0.102).
        assert m['avg']['reached_1e7'] == 53 and m['avgfl0.5']['reached_1e7'] == 58
        assert abs(m['avg']['m_stabilized_share'] - 0.8679245283) < 1e-6 and abs(m['avgfl0.5']['m_stabilized_share'] - 0.9655172414) < 1e-6
        assert abs(m['avg']['median_Etau_m'] - 0.0008088717274154084) < 1e-12 and abs(m['avgfl0.5']['median_Etau_m'] - 0.10218774977865178) < 1e-12
        assert abs(m['avg']['median_Etau_p'] - 0.001334700648592894) < 1e-12
    full = R.target_vs_stability()
    assert sum(r['trajectories'] for r in full['avgfloor']) == 5848 and len(full['mixture']) == 2, 'all 12 + 12 shards committed'
    print('target-vs-stability', json.dumps({r['variant']: [r['stabilized_share'], r['recovered_target_share']] for r in full['avgfloor']}),
          json.dumps({r['variant']: [r['m_stabilized_share'], r['median_Etau_m'], r['m_recovered_target_share']] for r in full['mixture_paired']}))
    print('n96 ladder, avgfloor, invalid-arm removal and owner-text scrub passed')


if __name__ == '__main__':
    main()
