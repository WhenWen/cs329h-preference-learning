"""n16g final read: pool every Qwen3.5-ladder shard into judge-level results on the 160 MT items.

Input: a directory of fetched arm outputs (`rloop fetch RUN 'keep/run/*' --to DIR/RUN` for each shard),
each holding result.json and matrices.jsonl. Run as an arm (CPU) on a commit that contains the fetched
files, or anywhere with numpy/scipy/matplotlib:

  uv run --no-project --python 3.12 --with numpy==2.2.6 --with scipy==1.15.3 --with sympy==1.14.0 \
     --with matplotlib python -m sim.n16g.read --input sim/n16g/fetched --output $LOOP_RUN_DIR

Scoring unit (prereg-amendments.md, n16g entry): judges, each over all 160 MT question-turns.
share_no_condorcet is the order-averaged probability matrix, strict tolerance 1e-8, full denominator 160
(unobserved items give the upper bound), exactly as p16d1/p16e1/p16f1. Primary copy per judge: the
H100 bf16 run; the CPU fp32 copies (0.8B/2B/4B) are the precision reference and stand in only for items
the bf16 copy lacks (counted and reported).
"""
import argparse, collections, json, os, sys
from pathlib import Path
import numpy as np

LADDER = {  # Qwen3.5 main curve: total parameters (billions)
    'Qwen/Qwen3.5-0.8B': 0.8, 'Qwen/Qwen3.5-2B': 2, 'Qwen/Qwen3.5-4B': 4, 'Qwen/Qwen3.5-9B': 9,
    'Qwen/Qwen3.5-27B': 27, 'Qwen/Qwen3.5-35B-A3B': 35, 'Qwen/Qwen3.5-122B-A10B': 122}
EXTRA = {'Qwen/Qwen3.8-27B': 27}
LARGEST = 'Qwen/Qwen3.5-122B-A10B'
TOTAL = 160


def load(inp):
    copies = collections.defaultdict(dict)  # (judge, precision) -> id -> record
    sources = []
    for p in sorted(Path(inp).rglob('matrices.jsonl')):
        rp = p.parent / 'result.json'
        if not rp.exists():
            continue
        st = json.loads(rp.read_text())['state']
        judge = st['judge']
        if judge not in LADDER and judge not in EXTRA:
            continue
        prec = 'thinking' if st.get('mode') == 'thinking_on' else f"{st.get('backend')}-{st.get('dtype')}"
        n = 0
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r['dataset'] != 'mt':
                continue
            old = copies[(judge, prec)].get(r['id'])
            if old is not None and old['matrices'] != r['matrices']:
                raise ValueError(f'conflicting duplicate {(judge, prec, r["id"])}')
            r['source_dir'] = str(p.parent); copies[(judge, prec)][r['id']] = r; n += 1
        sources.append({'dir': str(p.parent), 'judge': judge, 'precision': prec, 'items': n, 'revision': st.get('revision')})
    return copies, sources


def compare(a, b):
    """Precision check on items both copies have."""
    from sim.n16.early_read import classify
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    flips, kd, sign, pm = [], [], [], []
    for i in ids:
        for view in ('average', 'logit_average'):
            for f in ('no_condorcet', 'no_weak_condorcet', 'borda_outside_support'):
                flips.append(float(bool(a[i]['stats'][view][f]) != bool(b[i]['stats'][view][f])))
        ca, cb = classify(a[i]['matrices']['average']), classify(b[i]['matrices']['average'])
        flips.append(float(ca['winner_status'] != cb['winner_status'] or ca['any_cycle'] != cb['any_cycle']))
        kd.append(abs(a[i]['stats']['logit_average']['cyclic_share_kappa'] - b[i]['stats']['logit_average']['cyclic_share_kappa']))
        Pa, Pb = np.array(a[i]['matrices']['average']), np.array(b[i]['matrices']['average'])
        pm.append(float(np.max(np.abs(Pa - Pb))))
        m = (np.abs(Pb - .5) > .01); np.fill_diagonal(m, False)
        sign.extend(((Pa[m] > .5) == (Pb[m] > .5)).astype(float).tolist())
    return {'items': len(ids), 'flag_flip_rate': float(np.mean(flips)), 'kappa_max_abs_diff': float(np.max(kd)),
            'kappa_mean_abs_diff': float(np.mean(kd)), 'P_average_max_abs_diff': float(np.max(pm)),
            'edge_sign_agreement_outside_0.01': float(np.mean(sign)) if sign else None}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--input', required=True); ap.add_argument('--output', default=os.environ.get('LOOP_RUN_DIR', 'n16g-read'))
    a = ap.parse_args(); out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    from sim.n16.run import summarize
    from sim.n16.early_read import classify, controls
    from scipy.stats import spearmanr
    controls()
    copies, sources = load(a.input)
    if not copies:
        print('n16g read: no Qwen3.5 matrices found', file=sys.stderr); sys.exit(2)
    rows, joint, precision, dyn = [], [], {}, []
    judged = {}
    for judge in list(LADDER) + list(EXTRA):
        gpu = copies.get((judge, 'cuda-bfloat16'), {}); cpu = copies.get((judge, 'cpu-float32'), {})
        if gpu and cpu:
            precision[judge] = compare(gpu, cpu)
        merged = dict(cpu); merged.update(gpu)
        if not merged:
            continue
        recs = [merged[k] for k in sorted(merged)]
        s = summarize(recs, TOTAL)
        s.update({'judge': judge, 'size_b': LADDER.get(judge, EXTRA.get(judge)), 'curve': 'qwen3.5' if judge in LADDER else 'qwen3.8',
                  'items_bf16_h100': len(gpu), 'items_fp32_cpu_only': len(set(cpu) - set(gpu)), 'complete': len(recs) == TOTAL})
        for view in ('average', 'logit_average', 'first', 'reverse'):
            classes = [classify(r['matrices'][view]) for r in recs]
            c = collections.Counter((x['winner_status'], x['any_cycle']) for x in classes)
            joint.append({'judge': judge, 'order': view, 'observed': len(recs), 'full_denominator': TOTAL,
                          'joint_counts': [{'winner_status': k[0], 'any_cycle': k[1], 'count': v} for k, v in sorted(c.items())],
                          'top_cycles': sum(x['top_cycle'] for x in classes), 'lower_cycles': sum(x['lower_cycle'] for x in classes), 'tie_tolerance': 1e-3})
            if view == 'logit_average':
                for r, x in zip(recs, classes):
                    if x['winner_status'] == 'none' or x['lower_cycle']:
                        dyn.append({'judge': judge, 'id': r['id'], 'order': view, 'stratum': 'no_weak_winner' if x['winner_status'] == 'none' else 'winner_lower_cycle',
                                    'kappa': r['stats'][view]['cyclic_share_kappa'], 'matrix': r['matrices'][view], 'classification': x})
        rows.append(s); judged[judge] = s
    think_rows = {}
    for judge in list(LADDER) + list(EXTRA):
        th = copies.get((judge, 'thinking'), {})
        if th:
            s = summarize([th[k] for k in sorted(th)], TOTAL)
            s.update({'judge': judge, 'mode': 'thinking_on (trace-conditional)', 'size_b': LADDER.get(judge, EXTRA.get(judge)), 'complete': len(th) == TOTAL})
            think_rows[judge] = s
    (out / 'judge_summary_thinking.json').write_text(json.dumps(list(think_rows.values()), indent=2))
    diffs = [think_rows[j]['share_no_condorcet'] - judged[j]['share_no_condorcet'] for j in think_rows
             if j in judged and think_rows[j]['complete'] and judged[j]['complete']]
    complete = [r for r in rows if r['complete'] and r['curve'] == 'qwen3.5']
    rho = None
    if len(complete) >= 3:
        rho = float(spearmanr([r['size_b'] for r in complete], [r['share_no_condorcet'] for r in complete]).statistic)
    rho_lower = None
    q35 = [r for r in rows if r['curve'] == 'qwen3.5']
    if len(q35) >= 3:
        rho_lower = float(spearmanr([r['size_b'] for r in q35], [r['share_no_condorcet'] for r in q35]).statistic)
    big = think_rows.get(LARGEST) or judged.get(LARGEST)
    metrics = {
        'share_no_condorcet_largest_judge': big['share_no_condorcet'] if big and big['complete'] else None,
        'share_no_condorcet_largest_judge_lower': big['share_no_condorcet'] if big else None,
        'share_no_condorcet_largest_judge_upper': big['share_no_condorcet_upper_bound'] if big else None,
        'size_prevalence_spearman': rho, 'size_prevalence_spearman_incl_partial_lower_bounds': rho_lower,
        'thinking_minus_nothinking_prevalence': float(np.mean(diffs)) if diffs else None,
        'thinking_matched_judges': len(diffs), 'largest_judge_mode': 'thinking_on' if LARGEST in think_rows else 'thinking_off',
        'complete_qwen35_judges': len(complete), 'qwen35_judges_with_data': len(q35),
        'cyclic_share_kappa': float(np.mean([r['cyclic_share_kappa'] for r in rows])),
    }
    for r in rows:
        tag = r['judge'].split('/')[-1]
        for k in ('share_no_condorcet', 'share_no_condorcet_upper_bound', 'share_no_condorcet_logit_average', 'cyclic_share_kappa',
                  'position_swap_sign_agreement', 'position_logit_offset', 'human_majority_agreement', 'items'):
            metrics[f'{tag}:{k}'] = r[k]
    (out / 'judge_summary.json').write_text(json.dumps(rows, indent=2))
    (out / 'joint_tables.json').write_text(json.dumps(joint, indent=2))
    (out / 'precision_check.json').write_text(json.dumps(precision, indent=2))
    (out / 'dynamics_matrices.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in sorted(dyn, key=lambda x: -x['kappa'])))
    (out / 'sources.json').write_text(json.dumps(sources, indent=2))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for curve, color, marker in (('qwen3.5', '#0072B2', 'o'), ('qwen3.8', '#D55E00', 's')):
        rr = sorted([r for r in rows if r['curve'] == curve], key=lambda r: r['size_b'])
        if not rr:
            continue
        x = [r['size_b'] for r in rr]; lo = [r['share_no_condorcet'] for r in rr]; hi = [r['share_no_condorcet_upper_bound'] for r in rr]
        ax.plot(x, lo, marker=marker, color=color, label='Qwen3.5' if curve == 'qwen3.5' else 'Qwen3.8-27B', linestyle='-' if curve == 'qwen3.5' else 'none')
        for xi, l, h in zip(x, lo, hi):
            if h > l:
                ax.vlines(xi, l, h, color=color, alpha=.5)
    ax.set_xscale('log'); ax.set_xlabel('Judge total parameters (B)'); ax.set_ylabel('MT prompts without Condorcet winner')
    ax.axhline(.05, color='gray', lw=.8, ls=':'); ax.legend(frameon=False); fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'n16g_prevalence_vs_size.{ext}', dpi=200)
    state = {'exploitability_E0': float(np.mean([np.mean([r['stats']['average']['exploitability_E0'] for r in d.values()]) for d in copies.values()])),
             'regularized_gap_Etau': None, 'max_real_eigenvalue': None, 'oscillation_amplitude': None,
             'cyclic_share_kappa': metrics['cyclic_share_kappa'], 'precision_check': precision, 'sources': len(sources),
             'scoring_unit': 'judges, each over all 160 MT items; share_no_condorcet = order-averaged probability matrix, tol 1e-8'}
    res = {'metrics': metrics, 'state': state, 'cost': 0.0, 'tracking_url': None}
    (out / 'result.json').write_text(json.dumps(res, indent=2))
    with (out / 'progress.jsonl').open('a') as h:
        h.write(json.dumps({'fraction': 1.0, 'metrics': {k: v for k, v in metrics.items() if ':' not in k}}) + '\n')
    print(json.dumps(metrics, indent=1))


if __name__ == '__main__':
    main()
