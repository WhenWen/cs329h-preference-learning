"""CPU-host regressions for the n97 additions (synthetic rows, then the committed ledger snapshot; no jobs)."""
import gzip, json, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render97 as R


def row(i, node, arm, m, status='done', flags=()):
    return dict(id=f'r{i}', node=node, arm=arm, metrics=m, status=status, flags=list(flags), state_variables={})


def main():
    L = dict(expected_trajectories=60, observed_trajectories=60, reached_1e7=58, unfinished=2, wall_capped=1, errors=0)
    rows = [row(1, 'n16l', 'avg-full-s000', dict(L, mixture_converged_share=0.5, current_converged_share=0.1, mixture_bt_joint_share=.6)),
            row(2, 'n16l', 'avg-full-s001', dict(L, mixture_converged_share=1.0, current_converged_share=0.0, mixture_bt_joint_share=1.)),
            row(3, 'n16l', 'avg-full-s001', dict(L, mixture_converged_share=0.0), status='failed'),        # failed copy never counts
            row(4, 'n16l', 'avg-full-s002', dict(L, mixture_converged_share=1.0), flags=['store read error']),  # flagged shard never counts
            row(5, 'n16l', 'avg-full-check', dict(L, mixture_converged_share=1.0)),                         # not a production shard
            row(10, 'n16k', 'n16k-r00-f0.1_0.2', {'runs': 128, 'expected_runs': 128, 'on_f0.1_converged_share': 0.0, 'on_f0.1_recovery_share': 0.0,
                                                    'avg_f0.1_converged_share': .09375, 'avg_f0.1_recovery_share': 0.0,
                                                    'on_f0.2_converged_share': .6875, 'on_f0.2_recovery_share': .03125,
                                                    'avg_f0.2_converged_share': .9375, 'avg_f0.2_recovery_share': 0.0}),
            row(11, 'n16k', 'n16k-r01-f0.1_0.2', {'runs': 64, 'expected_runs': 64, 'on_f0.1_converged_share': 0.5, 'on_f0.1_recovery_share': 0.25,
                                                   'avg_f0.1_converged_share': 0., 'avg_f0.1_recovery_share': 0.,
                                                   'on_f0.2_converged_share': 0., 'on_f0.2_recovery_share': 0., 'avg_f0.2_converged_share': 1., 'avg_f0.2_recovery_share': 0.}),
            row(12, 'n06f', 'n06f-n4-unif-hi-s00', {'samples_accepted': 10, 'trajectories': 500, 'trajectories_converged': 500, 'nonconverged': 0, 'max_late_l1': 1e-8}),
            row(13, 'n06f', 'n06f-n4-unif-hi-s01', {'samples_accepted': 4, 'trajectories': 200, 'trajectories_converged': 199, 'nonconverged': 1, 'max_late_l1': 2e-3})]
    l = R.n16l(rows)
    assert l['shards_done'] == 2 and l['trajectories_in_done_shards'] == 120 and l['final_read'] is None and not l['final']
    assert l['pool']['mixture_converged_share'] == 90 and abs(l['mixture_converged_share_full_denominator'] - 90 / 17004) < 1e-15
    assert abs(l['mixture_converged_share_done_shards'] - 0.75) < 1e-12 and abs(l['current_converged_share_done_shards'] - 6 / 120) < 1e-12
    rows.append(row(20, 'n16l', 'final-read', {'mixture_converged_share': .81, 'current_converged_share': .2, 'missing_shards': 0}))
    assert R.n16l(rows)['final'] and R.n16l(rows)['final_read']['run'] == 'r20'
    k = {(r['variant'], r['floor']): r for r in R.n16k(rows)['table']}
    assert k[('on', 0.2)]['trajectories'] == 48 and k[('on', 0.2)]['stabilized'] == 22 and k[('on', 0.2)]['recovered'] == 1, k[('on', 0.2)]
    assert k[('on', 0.1)]['stabilized'] == 8 and k[('on', 0.1)]['recovered'] == 4 and k[('avg', 0.2)]['stabilized'] == 46
    assert all(r['source'] == 'shard pool (partial)' for r in k.values())
    rows.append(row(21, 'n16k', 'final-read', {'on_f0.2_converged_share': .7, 'on_f0.2_recovery_share_p': .05, 'on_f0.2_recovery_share_m': .06,
                                               'best_recovery_share_Etau_le_0p01': .05, 'best_recovery_variant': 'on_f0.2'}))
    k2 = {(r['variant'], r['floor']): r for r in R.n16k(rows)['table']}
    assert k2[('on', 0.2)]['stabilized_share'] == .7 and k2[('on', 0.2)]['recovered_share'] == .05 and k2[('on', 0.2)]['source'] == 'final-read r21'
    assert k2[('avg', 0.2)]['source'] == 'shard pool (partial)', 'a pair missing from the final read keeps its shard pool'
    f = R.n06f(rows)
    assert f['shards_done'] == 2 and f['pool']['trajectories'] == 700 and f['pool']['nonconverged'] == 1 and f['max_late_l1'] == 2e-3
    sc = [dict(node='n04', id='p04a', metric='label_agreement', op='>=', value=.98, held=True, measured=.9832,
               provenance={'unit': 'cells', 'numerator': 3982, 'denominator': 4050}, score_source={'kind': 'cell_counts', 'evidence_run': 'r7225'}, correction_job='j0331'),
          dict(node='n06c', id='p06c1', metric='certified', op='>=', value=1, held=None, measured=None, score_source={'kind': 'pending_audit'}, correction_job='j0311'),
          dict(node='n02', id='p02a', metric='label_agreement', op='>=', value=.95, held=False, measured=.9, score_source={'kind': 'cell_counts'}, correction_job='j0300'),
          dict(node='n02', id='p02a', metric='label_agreement', op='>=', value=.95, held=True, measured=.988, score_source={'kind': 'cell_counts', 'evidence_run': 'r15413'}, correction_job='j0498')]
    a = R.audited(sc)
    assert [(x['node'], x['id'], x['held'], x['correction_job']) for x in a] == [('n02', 'p02a', True, 'j0498'), ('n04', 'p04a', True, 'j0331')], a
    # Real-data table: verdict from the node's frozen prediction on its final-read; no final-read = PARTIAL, no verdict.
    plan = {'n20:p20a': dict(node='n20', id='p20a', metric='datasets_rejecting_bt_at_005', op='>=', value=3),
            'n26:p26a': dict(node='n26', id='p26a', metric='reproduced_p_value_32model', op='<=', value=0.05)}
    rows += [row(30, 'n20', 'final-read', {'datasets_rejecting_bt_at_005': 2, 'arena_p_value': 0.003, 'arena_null_q95': 0.1, 'note_count': 4}),
             row(31, 'n26', 'arm-000', {'reproduced_p_value_32model': 0.01})]
    rd = {r['node']: r for r in R.realdata(rows, {'n20': {'status': 'done'}}, plan)['rows']}
    assert rd['n20']['final_read'] == 'r30' and rd['n20']['predictions'] == [{'id': 'p20a', 'claim': 'datasets_rejecting_bt_at_005 >= 3', 'measured': 2.0, 'verdict': 'failed'}]
    assert rd['n20']['detail'] == {'arena_p_value': 0.003, 'arena_null_q95': 0.1}, rd['n20']['detail']
    assert rd['n26']['final_read'] is None and rd['n26']['predictions'][0]['verdict'] == 'pending', 'a shard is not a final-read'
    plan['n24:p24a'] = dict(node='n24', id='p24a', metric='neural_tabular_label_agreement', op='>=', value=0.7)
    rows += [row(32, 'agent-j0680', 'final-read', {'neural_tabular_label_agreement': 1.0, 'configurations': 4}),
             row(33, 'n27', 'n27-quick-matched-contrast-Qwen3.5-27B', {'cycle_on_minus_off': .018, 'cycle_on_minus_off_low': .0085, 'cycle_on_minus_off_high': .028})]
    rd2 = {r['node']: r for r in R.realdata(rows, {}, plan)['rows']}
    assert rd2['n24']['final_read'] == 'r32' and rd2['n24']['predictions'][0]['verdict'] == 'held', rd2['n24']
    assert rd2['n27']['detail'].get('r33:cycle_on_minus_off') == .018 and rd2['n26']['final_read'] is None
    md = '\n'.join(R.realdata_md({'rows': list(rd.values())}))
    assert 'PARTIAL' in md and 'p20a' in md and 'Superseded' in md
    # q0068 gate: blocks and real-data row nodes gate; extensions and the unit-audit list are reported only; n24 lapses at 13:15 UTC.
    import datetime
    st = {n: {'status': 'done'} for n in R.GATE_NODES}; st['n16l'] = {'status': 'running'}; st['n24'] = {'status': 'launching'}
    early = datetime.datetime(2026, 11, 29, 10, 0, tzinfo=datetime.timezone.utc); late = datetime.datetime(2026, 11, 29, 14, 0, tzinfo=datetime.timezone.utc)
    b, rep = R.gate97(['block 3 is not final', 'n03: running', 'scoring-unit audit incomplete: p1'], st, early)
    assert b == ['block 3 is not final', 'n24: launching'] and 'n16l: running' in rep and rep[0].startswith('scoring-unit'), (b, rep)
    b, rep = R.gate97([], st, late)
    assert b == [] and any(x.startswith('n24: launching (past') for x in rep), (b, rep)
    st['n23'] = {'status': 'running'}
    assert R.gate97([], st, late)[0] == ['n23: running'], 'the pooled figure (n23) gates'
    h = R.holm({'a': 0.01, 'b': 0.04, 'c': 0.03})
    assert abs(h['a'] - 0.03) < 1e-12 and abs(h['c'] - 0.06) < 1e-12 and abs(h['b'] - 0.06) < 1e-12, h
    dr = [row(40, 'n20', 'xtest-arena-primary', {'dataset': 'arena', 'variant': 'primary', 'T_obs': .011, 'p_value': .011, 'null_q95': .0077, 'votes': 10}),
          row(41, 'n20', 'xtest-prism-primary', {'dataset': 'prism', 'variant': 'primary', 'T_obs': .004, 'p_value': .117}),
          row(42, 'n20', 'xtest-arena-ties-dropped', {'dataset': 'arena', 'variant': 'drop', 'p_value': .002}),
          row(43, 'n21', 'n21-arena-prompt-f0', {'dataset': 'arena', 'scheme': 'prompt', 'fold': 0, 'gain_per_vote': -0.002}),
          row(44, 'n21', 'n21-arena-prompt-f1', {'dataset': 'arena', 'scheme': 'prompt', 'fold': 1, 'gain_per_vote': 0.004})]
    dr.append(row(45, 'n97', 'n97-posaware-rapidata-style', {'dataset': 'rapidata-style', 'variant': 'posaware', 'T_obs': .0078, 'p_value': .3, 'position_delta': .12, 'null_q95': .01}))
    dr.append(row(46, 'n20', 'xtest-rapidata-style-primary', {'dataset': 'rapidata-style', 'variant': 'primary', 'T_obs': .0078, 'p_value': .0005}))
    dts = {r['dataset']: r for r in R.dataset_table(dr)['rows']}
    assert dts['rapidata-style']['p_position_aware'] == .3 and dts['rapidata-style']['position_aware_run'] == 'r45'
    smd = '\n'.join(R.dataset_md(R.dataset_table(dr)))
    assert 'rejects position-blind BT' in smd and 'r45' in smd
    dr = dr[:-2]
    dt = {r['dataset']: r for r in R.dataset_table(dr)['rows']}
    assert dt['arena']['p_holm'] == 0.022 and dt['arena']['reject_holm_005'] and dt['prism']['reject_holm_005'] is False
    assert dt['arena']['p_ties_dropped'] == .002 and dt['arena']['n21_folds'] == 2 and abs(dt['arena']['n21_mean_gain_per_vote'] - .001) < 1e-12
    assert 'rejects BT' in '\n'.join(R.dataset_md(R.dataset_table(dr)))
    tbr = [row(50, 'agent-j0650', 'n97-target-bias-n16c', {'matrices': 48, 'cyclic_matrices': 40, 'same_tau_obs_median_tauall': .7,
            'same_tau_cf_median_tauall': .68, 'nonbt_attributed_mean_tauall': .01, 'nonbt_attributed_mean_lo_tauall': .005,
            'nonbt_attributed_mean_hi_tauall': .02, 'control_r23249_same_tau_cf_median': .68076, 'control_cf_dbt_max_l1': 1e-12}),
           row(51, 'n28', 'final-read', {'egpo_tuned_share': 1.0, 'egpo_tuned_median_d_ptau': 1e-15, 'egpo_tuned_median_Etau': 0.})]
    tb = R.target_bias(tbr)
    assert tb['sources'][1]['run'] == 'r50' and tb['sources'][0]['run'] is None and tb['endpoints'][0]['run'] == 'r51'
    tmd = '\n'.join(R.target_bias_md(tb))
    assert 'never evidence of cycles' in tmd and '0.68076' in tmd and 'pending' in tmd and 'BT projection' in tmd and 'attributed to non-BT' not in tmd
    # Real committed snapshot: every reduction runs on the full ledger without error.
    real = json.loads(gzip.decompress((R.INPUT / 'ledger.json.gz').read_bytes()))
    rl, rk, rf = R.n16l(real), R.n16k(real), R.n06f(real)
    rc = R.generic_final(real, 'n06c')
    assert rc['final_read'] and rc['final_read']['metrics']['converged'] == rc['final_read']['metrics']['trajectories'], 'n06c r13991: all converge'
    print(json.dumps({'n16l_shards': rl['shards_done'], 'n16k_shards': rk['shards_done'], 'n16k_rows': len(rk['table']),
                      'n06f_shards': rf['shards_done'], 'n06f_converged_share': rf['converged_share_pool'],
                      'n06c': rc['final_read']['run']}))
    print('n97 regressions passed')


if __name__ == '__main__':
    main()
