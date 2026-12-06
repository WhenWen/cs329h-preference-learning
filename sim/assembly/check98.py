"""n98 check on a CPU host, after run97.sh.

Re-derives every number of the n98 05:15 section (sections/n98-frozen-0515.md) from the
source tables copied into inputs/n98 (n21 r21135, n22 r24222, n24 r23763, n23 audit), and
checks that each printed value is the source value rounded as printed. Adds n98 metrics to
the n97 pass's result.json: sections_final (from run97), numbers checked, mismatches.
"""
import csv, json, os, pathlib, re, sys

HERE = pathlib.Path(__file__).parent / 'inputs/n98'
OUT = pathlib.Path(os.environ['LOOP_RUN_DIR'])


def rows(name):
    with open(HERE / name) as f:
        return list(csv.DictReader(f))


def table(md, header_start):
    """Rows of the first markdown table whose header starts with header_start."""
    lines = md.splitlines()
    for i, l in enumerate(lines):
        if l.startswith('| ' + header_start):
            out = []
            for r in lines[i + 2:]:
                if not r.startswith('|'):
                    break
                out.append([c.strip() for c in r.strip('|').split('|')])
            return out
    raise SystemExit(f'table {header_start!r} not found')


checks, bad = [], []


def same(label, printed, value):
    printed = printed.replace('−', '-').replace('+', '').strip()
    dec = len(printed.split('.')[1]) if '.' in printed else 0
    ok = abs(float(printed) - value) <= 0.5 * 10 ** -dec + 1e-12
    checks.append(label)
    if not ok:
        bad.append({'what': label, 'printed': printed, 'source': value})


def main():
    md = (HERE / 'n98-frozen-0515.md').read_text()
    # (b) n21 held-out gains, best cyclic model, strict folds.
    src = {(r['dataset'], r['scheme']): r for r in rows('n21-r21135-heldout-gains.csv')
           if r['model'] == 'best_cyclic' and r['strict'] == 'True'}
    names = {'Arena': ('arena', 'prompt'), 'Rapidata style': ('rapidata-style', 'prompt'),
             'Rapidata coherence': ('rapidata-coherence', 'prompt'), 'Rapidata alignment': ('rapidata-alignment', 'prompt'),
             'Summarize comparisons': ('summarize', 'rater'), 'Summarize axis overall': ('axis', 'rater'),
             'MultiPref': ('multipref', 'rater'), 'PRISM': ('prism', 'prompt'), 'PRISM (sensitivity)': ('prism', 'rater'),
             'R6 aspects (not human)': ('r6', 'prompt')}
    n21_pos = 0
    for r in table(md, 'dataset | held-out unit'):
        if r[0] not in names:
            continue
        key = names[r[0]]
        hit = src.get(key) or next((v for (d, s), v in src.items() if d.startswith(key[0]) and s == key[1]), None)
        if hit is None:
            bad.append({'what': f'n21 {r[0]}', 'printed': r[2], 'source': 'missing'}); continue
        same(f'n21 {r[0]} gain', r[2], float(hit['gain_per_vote']))
        lo, hi = re.findall(r'[-+−]?\d+\.\d+', r[3])
        same(f'n21 {r[0]} lo', lo, float(hit['ci_low'])); same(f'n21 {r[0]} hi', hi, float(hit['ci_high']))
        if float(hit['ci_low']) > 0 and 'not human' not in r[0]:
            n21_pos += 1
    # (c) n22 precision and trace rows.
    pt = {(r['judge'], r['mode']): r for r in rows('n22-r24222-precision-and-trace.csv')}
    for judge in ('Qwen/Qwen3.5-27B', 'Qwen/Qwen3.5-122B-A10B', 'Qwen/Qwen3.8-27B'):
        r = pt[(judge, 'fp32')]
        m = re.search(re.escape(judge.split('/')[1]) + r' ([\d.]+)% → ([\d.]+)%, ([−\-\d.]+) pp \[([−\-\d.]+), ([−\-\d.]+)\]', md)
        if not m:
            bad.append({'what': f'n22 {judge} fp32', 'printed': None, 'source': 'line not found'}); continue
        ci = json.loads(r['paired_ci95'])
        for lab, p, v in zip(('base', 'new', 'gap', 'lo', 'hi'), m.groups(),
                             (100 * float(r['baseline_prevalence']), 100 * float(r['new_prevalence']), 100 * float(r['gap']), 100 * ci[0], 100 * ci[1])):
            same(f'n22 {judge} fp32 {lab}', p, v)
    r = pt[('Qwen/Qwen3.5-27B', 'eight_trace_probability_mean')]
    ci = json.loads(r['paired_ci95'])
    m = re.search(r'Qwen3.5-27B: PARTIAL, (\d+)/160 prompts, .*?, ([−\-\d.]+) pp \[([−\-\d.]+), ([−\-\d.]+)\]', md)
    same('n22 27B trace items', m.group(1), float(r['items']))
    for lab, p, v in zip(('gap', 'lo', 'hi'), m.groups()[1:], (100 * float(r['gap']), 100 * ci[0], 100 * ci[1])):
        same(f'n22 27B trace {lab}', p, v)
    trace_27b_complete = r['complete'] == 'True'
    # (e) n24 per configuration.
    cfg = {r['configuration']: r for r in rows('n24-r23763-configurations.csv')}
    label = {'IPO, on-policy': 'ipo-onpolicy', 'IPO, past-policy average': 'ipo-average',
             'DPO, on-policy': 'dpo-onpolicy', 'DPO, past-policy average': 'dpo-average'}
    for r in table(md, 'configuration | label agreement'):
        c = cfg[label[r[0]]]
        a, cy, co = r[1].split(' / ')
        same(f'n24 {r[0]} all', a, float(c['label_agreement'])); same(f'n24 {r[0]} cyclic', cy, float(c['cyclic_label_agreement']))
        same(f'n24 {r[0]} control', co, float(c['control_label_agreement']))
        same(f'n24 {r[0]} converge', r[2], float(c['neural_policy_convergence_share']))
        same(f'n24 {r[0]} osc', r[3], float(c['cyclic_neural_oscillation_share']))
        same(f'n24 {r[0]} radius', r[5], float(c['network_onpolicy_spectral_radius']))
        if r[4] != c['network_predicted_label'] or r[6] not in c['tracking_url']:
            bad.append({'what': f'n24 {r[0]} label/url', 'printed': r[4:7], 'source': [c['network_predicted_label'], c['tracking_url']]})
    n23 = json.loads((HERE / 'n23-j0705-audit-summary.json').read_text())['status_counts']
    for k in ('done', 'failed', 'cancelled'):
        m = re.search(r'([\d,]+) arms done, (\d+) failed.*?, (\d+) cancelled', md)
        same(f'n23 {k}', m.group({'done': 1, 'failed': 2, 'cancelled': 3}[k]).replace(',', ''), float(n23.get(k, 0)))

    res_path = OUT / 'result.json'
    result = json.loads(res_path.read_text()) if res_path.exists() else {'metrics': {}, 'state': {}}
    if 'sections_final' not in result['metrics']:
        raise SystemExit('run97 pass produced no sections_final; no n98 result')
    result['metrics'].update({'n98_numbers_checked': len(checks), 'n98_mismatches': len(bad),
                              'n21_human_datasets_positive_ci': n21_pos,
                              'n22_27b_trace_complete': int(trace_27b_complete),
                              'n23_arms_done': n23.get('done', 0)})
    result.setdefault('state', {}).update({'n98_section': 'sections/n98-frozen-0515.md', 'n98_cutoff_pst': '2026-11-29 05:15'})
    (OUT / 'results').mkdir(exist_ok=True)
    (OUT / 'results/n98-check.json').write_text(json.dumps({'checked': checks, 'mismatches': bad}, indent=1))
    res_path.write_text(json.dumps(result, indent=2, allow_nan=False))
    with open(OUT / 'progress.jsonl', 'a') as h:
        h.write(json.dumps({'fraction': 1.0, 'metrics': {'sections_final': result['metrics']['sections_final'],
                                                         'n98_mismatches': len(bad)}}) + '\n')
    print(json.dumps({'sections_final': result['metrics']['sections_final'], 'checked': len(checks), 'mismatches': bad}, indent=1))


if __name__ == '__main__':
    main()
