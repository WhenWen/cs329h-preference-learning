"""CPU-only n99 assembly: saved results, no resimulation or frozen-score changes."""
import csv, json, os, pathlib, shutil

INPUT = pathlib.Path(__file__).resolve().parent/'inputs/n99'
GROUPS = ('fixed_point_convergence', 'local_growth_evidence', 'sustained_nonlinear_fates', 'unresolved')
UNRESOLVED = {'slow','timeout','unresolved','fixed_point_failure','parent_tail_unresolved','parent_unresolved','solver_fail'}


def breakdown(rows):
    out = {s: dict.fromkeys(GROUPS, 0) for s in ('small','large')}
    for r in rows:
        t, o = r['theory'], r['observed']
        if t == 'stable' and o == 'converged':
            group = GROUPS[0]
        elif t == 'unstable' and o == 'local_growth':
            group = GROUPS[1]
        elif o in UNRESOLVED or (t == 'sign-unresolved' and o == 'converged'):
            group = GROUPS[3]
        else:
            # New sustained fate labels require their saved nonlinear certificate,
            # not an inference from an instability sign or a large excursion.
            raise ValueError('Unqualified saved label: '+repr(r))
        out[r['start']][group] += int(r['cells'])
    return out


def csvrows(name):
    with (INPUT/name).open() as f: return list(csv.DictReader(f))


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = pathlib.Path(os.environ['LOOP_RUN_DIR']); res=out/'results'; figs=out/'figures'
    source_dir=res/'n99-sources'; source_dir.mkdir(exist_ok=True)
    for f in INPUT.iterdir():
        if f.is_file(): shutil.copyfile(f,source_dir/f.name)
    groups=breakdown(json.loads((INPUT/'n23-label-counts.json').read_text()))
    table=csvrows('n23-extension-agreement.csv')
    pooled={r['start']:r for r in table if r['source']=='pooled'}
    for start,g in groups.items():
        p=pooled[start]
        assert sum(g.values()) == int(p['original_cells'])
        assert g['unresolved'] == int(p['updated_unresolved'])
        assert sum(g[k] for k in GROUPS[:3]) == int(p['updated_resolved'])
    # The archived final score is a local-stability score, never a nonlinear-fate success rate.
    frozen=json.loads((INPUT/'n23-result.json').read_text())['metrics']
    assert float(pooled['small']['updated_resolved_only']) == frozen['pooled_resolved_only_agreement']
    assert float(pooled['small']['updated_strict']) == frozen['label_agreement']
    (res/'n99-n23-groups.json').write_text(json.dumps(dict(groups=groups,source='r24232',
        scope='small and large starts separate',frozen_scores_unchanged=True),indent=2))
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42})
    fig, ax=plt.subplots(figsize=(10,4.3))
    colors=['#0072B2','#E69F00','#009E73','#999999']
    labels=['Fixed-point convergence','Local growth only','Sustained nonlinear fate','Unresolved']
    for i,start in enumerate(('small','large')):
        left=0; total=sum(groups[start].values())
        for j,key in enumerate(GROUPS):
            width=groups[start][key]/total
            ax.barh(i,width,left=left,color=colors[j],label=labels[j] if i==0 else None)
            left+=width
    ax.set_yticks([0,1],['Small start (local score)','Large start (separate)'])
    ax.invert_yaxis(); ax.set_xlim(0,1); ax.set_xlabel('Share of original cells; unresolved cells retained')
    ax.set_title('Pooled real-matrix dynamics: four evidence groups (r24232)')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.21),ncol=2,frameon=False)
    s=groups['small']; l=groups['large']
    fig.text(.02,.01, 'Counts (convergence / growth / sustained / unresolved):\n'
             f"small: {s[GROUPS[0]]:,} / {s[GROUPS[1]]:,} / 0 / {s[GROUPS[3]]:,}; "
             f"large: {l[GROUPS[0]]:,} / 0 / 0 / {l[GROUPS[3]]:,}.\n"
             'Growth resolution uses the predicted sign; 100% resolved-only is local-stability agreement.',fontsize=9)
    fig.subplots_adjust(left=.24,right=.98,top=.85,bottom=.42)
    for ext in ('png','pdf'): fig.savefig(figs/('n99-pooled-four-groups.'+ext),dpi=200)
    plt.close(fig)
    n22=json.loads((INPUT/'n22-result.json').read_text())['metrics']
    n25=json.loads((INPUT/'r24235-result.json').read_text())['metrics']
    n27=json.loads((INPUT/'r24240-result.json').read_text())['metrics']
    # Verify n25's scoring unit against the complete per-judge table, rather than arm means.
    xu=[r for r in csvrows('n25-table.csv') if r['panel']=='xu20' and r['template']=='ae2'
        and r['mode']=='thinking_off' and r['view']=='logit_avg']
    shares=[float(r['share_bt_top_outside_ml_support_on_cyclic']) for r in xu
            if r['share_bt_top_outside_ml_support_on_cyclic']]
    assert max(shares) == n25['share_bt_top_outside_ml_support_on_cyclic']
    md=['## After the 05:15 cutoff: n99 refreshed evidence\n',
        'This update supersedes the incomplete n22, n23 and n25 readings in the frozen snapshot. '
        'The frozen snapshot and prediction scores are retained. Counts below are measured; grouping and completeness are derived bookkeeping.\n',
        '### Pooled real-matrix dynamics: local stability versus nonlinear fate\n',
        '| start | fixed-point convergence | local-growth evidence | sustained nonlinear fates | unresolved | total |',
        '|---|---:|---:|---:|---:|---:|']
    for start,g in groups.items():
        md.append('| '+start+' | '+' | '.join(f'{g[k]:,}' for k in GROUPS)+f' | {sum(g.values()):,} |')
    md += ['\nMEASURED (r24232; q0088). The small-start resolved-only local-stability agreement is '
           f"{frozen['pooled_resolved_only_agreement']:.6f}; strict agreement is {frozen['label_agreement']:.6f}. "
           'The four groups above retain the original denominator. Group (ii) consists of predicted-unstable '
           'cells with at least 100× deviation growth (saved nonlinear_fate = local_growth_only). Its resolution rule '
           'uses the predicted sign, so it is not an independent check of nonlinear behaviour. Zero certified sustained '
           'nonlinear fates in this saved-label panel does not imply their absence in nature. Neither local growth nor '
           'the 100% resolved-only score validates ultimate limit cycles or lock-in. Large starts are kept separate. '
           'Unresolved cells are neither agreements nor disagreements. The frozen p23a score is unchanged.\n',
           'Figure: [four evidence groups](../figures/n99-pooled-four-groups.png) '
           '([PDF](../figures/n99-pooled-four-groups.pdf)). '
           '[Counts](n99-n23-groups.json); [saved labels](n99-sources/n23-label-counts.json); '
           '[per-source original and extended denominators](n99-sources/n23-extension-agreement.csv).\n',
           '### Final judge robustness, ranking, and audit reads\n',
           '| read | measurement and unit | result |', '|---|---|---|',
           f"| n22 r24238 | 27B trace-averaged minus single-trace no-winner prevalence, complete paired panel | {n22['trace_averaged_minus_single_trace_prevalence_27b']:.4f} |",
           f"| n22 r24238 | median across 25 MT judge/mode cells: share of no-winner matrices with at least one cycle whose weakest edge > 0.05 | {n22['robust_cycle_share_edge_gt_005_median']:.2f} |",
           f"| n25 r24235 | minimum BT/Borda rank agreement over observed instructions/configurations | {n25['bt_borda_rank_agreement']:.3f} |",
           f"| n25 r24235 | maximum across xu20/ae2 thinking-off judges, logit-average: BT top outside lottery support among cyclic instructions | {100*n25['share_bt_top_outside_ml_support_on_cyclic']:.2f}% |",
           f"| n25 r24235 | corresponding median across judges | {100*n25['share_bt_top_outside_ml_support_on_cyclic_median_judge']:.2f}% |",
           f"| n27 r24240 | 35B-A3B thinking-off, qualified common-win-rate-scale fits | {n27['top_set_agreements']}/{n27['qualified_fits']} top sets agree; {n27['rank_reversals_beyond_bound']} rank reversals beyond bound |",
           '\nThe 8.9% n25 result is a maximum across judges, not a pooled instruction prevalence. '
           f"The read has {n25['judge_configs_complete']} complete configurations of {n25['judge_configs']}; partial configurations stay labelled in its table. "
           'The n27 audit identifies the single legacy disagreement as a tolerance-induced near tie; it supersedes only '
           'that agreement calculation, with no inference or refit and no claim that all RewardBench2 work is complete.\n',
           '| n22 complete paired panel | turns | new prevalence | paired gap | question-cluster 95% interval for gap |',
           '|---|---:|---:|---:|---|']
    for r in csvrows('n22-precision-and-trace.csv'):
        md.append(f"| {r['judge']} / {r['mode']} ({'complete' if r['complete']=='True' else 'partial'}) | {r['items']} | {r['new_prevalence']} | {r['gap']} | {r['paired_question_cluster_ci95']} |")
    md += ['\nq0086: zero observed events are not zero prevalence. Independent units are the 80 MT questions, '
           'not the 160 turns. For a complete zero-event panel the exact one-sided 95% upper bound is '
           '1 − 0.05^(1/80), about 3.68%, also conservative for turn prevalence. Directed cycles below a '
           'Condorcet winner are counted separately. [Zero-event counts and bounds](n99-sources/n22-zero-event-bounds.csv).\n',
           '[n25 full per-judge table](n99-sources/n25-table.csv); [n27 audit](n99-sources/r24240-result.json); '
           '[source paths](n99-sources/sources.json).\n',
           'Confidence: above 99% in the deterministic saved-file counts conditional on these inputs and validation checks. '
           'No new random seeds were run. The paired trace interval includes zero, so the observed −0.0125 does not '
           'establish a general reduction from trace averaging; missing future panels supply no evidence.\n']
    (res/'n99-assembly.md').write_text('\n'.join(md))
    result=json.loads((out/'result.json').read_text())
    # check98 reports the frozen 05:15 state; qualify its historical counters
    # before exposing current n99 metadata so the complete trace panel is not labelled missing.
    for key in ('n22_27b_trace_complete', 'n23_arms_done'):
        if key in result['metrics']:
            result['metrics']['n98_frozen_'+key] = result['metrics'].pop(key)
    paired = [r for r in csvrows('n22-precision-and-trace.csv')
              if r['judge']=='Qwen/Qwen3.5-27B' and r['mode']=='eight_trace_probability_mean']
    assert len(paired)==1 and paired[0]['complete']=='True'
    result['metrics']['n22_27b_trace_complete'] = 1
    result['metrics']['figure_pairs'] = len({p.stem for p in figs.glob('*.png')} & {p.stem for p in figs.glob('*.pdf')})
    result['metrics'].update(n99_four_group_check_pass=1,n23_fixed_point_convergence=s[GROUPS[0]],
        n23_local_growth_evidence=s[GROUPS[1]],n23_sustained_nonlinear_fates=s[GROUPS[2]],n23_unresolved=s[GROUPS[3]])
    result['state'].update(n99_source_runs=['r24232','r24235','r24238','r24240'],
        n99_interpretation='local-stability agreement; nonlinear fates separate',n99_after_cutoff=True)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    with (out/'progress.jsonl').open('a') as f:
        f.write(json.dumps(dict(fraction=1.0,metrics=dict(sections_final=result['metrics']['sections_final'],n99_four_group_check_pass=1)))+'\n')
    print(json.dumps(dict(sections_final=result['metrics']['sections_final'],ready=result['metrics']['ready'],n23_groups=groups)))

if __name__=='__main__': main()
