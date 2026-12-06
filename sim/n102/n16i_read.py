"""n16i final read: pool every cell arm from the exchange prefix and answer the node's question.

Per (judge, cell): items covered, prevalence (share_no_condorcet = order-averaged probability matrix, strict 1e-8; also
no-weak, the 1e-3 band, exact-tie pair share), comparisons against the CPU fp32 copy and the n16g H100 HF bf16 copy,
and cross-cell comparisons on the 24-item subset (engine at fixed dtype, dtype at fixed engine, head32 vs fp32).
Prediction p16i1: bf16_vs_fp32_prevalence_gap_0p8b = share_no_condorcet(n16g H100 HF bf16, 160 items)
  - share_no_condorcet(fp32 copy, 160 items); fp32 copy = H100 HF fp32 if it covers all 160 items, else the CPU fp32 copy.
Thinking on minus off, same engine and dtype (vLLM bf16 both sides) where both cover the same items, with the dtype row
(thinking-on readout rescored in HF fp32 on the same traces vs thinking-off fp32) beside it.
"""
import argparse, csv, json, os
from pathlib import Path
import numpy as np

SUBSET = 24
SHORT = {'Qwen/Qwen3.5-0.8B': '0p8b', 'Qwen/Qwen3.5-2B': '2b', 'Qwen/Qwen3.5-4B': '4b', 'Qwen/Qwen3.5-9B': '9b',
         'Qwen/Qwen3.5-27B': '27b', 'Qwen/Qwen3.8-27B': 'q38_27b', 'Qwen/Qwen3.5-35B-A3B': '35b_a3b', 'Qwen/Qwen3.5-122B-A10B': '122b_a10b'}


def run(exchanges, out, nodes=(None, 'n16i', 'n102')):
    """n102 copy of sim/n16i/read.py (514b9ffd). Two changes only: it lists several exchange prefixes in order (the
    n16i exchange first, so an original n16i copy wins and any n102 rerun of the same items is recorded as a
    duplicate with its max |d logit|: the reproducibility check), and it also accepts cells written by node n102.
    Writes its tables under `out` and returns (metrics, state) instead of exiting on a missing 0.8B copy."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    from sim.n16i import compare as C; assert C.self_test()
    refs = C.load_refs()
    manifest = json.loads(Path('sim/n16/items.json').read_text())
    order = [x['id'] for x in manifest['items'] if x['dataset'] == 'mt']; subset = order[:SUBSET]
    import fsspec
    copies, runs, conflicts = {}, [], []
    rdirs = []
    for ex in exchanges:
        fs, root = fsspec.core.url_to_fs(ex)
        try:
            rdirs += [(fs, d) for d in sorted(fs.ls(root, detail=False))]
        except FileNotFoundError:
            print(f'n16i read: no runs under {ex}', flush=True)
    for fs, rdir in rdirs:
        try:
            res = json.loads(fs.cat_file(f'{rdir}/result.json'))
        except FileNotFoundError:
            continue
        st = res['state']
        if st.get('node') not in nodes:
            continue
        runs.append({'run': st.get('run') or rdir.rsplit('/', 1)[-1], 'judge': st['judge'], 'cell': st['cell'], 'start': st['start'], 'count': st['count']})
        names = ['pairs.jsonl'] + (['think_ref_pairs.jsonl'] if st['mode'] == 'trace' else [])
        for name in names:
            for line in fs.cat_file(f'{rdir}/{name}').decode().splitlines():
                r = json.loads(line); key = (r['judge'], r['cell'])
                c = {'ij': r['ij'], 'd_first': r['d_first'], 'd_reverse': r['d_reverse']}
                old = copies.setdefault(key, {}).get(r['id'])
                if old is not None:
                    d = max(abs(x - y) for x, y in zip(old['d_first'] + old['d_reverse'], c['d_first'] + c['d_reverse']))
                    conflicts.append({'judge': key[0], 'cell': key[1], 'id': r['id'], 'max_abs_dlogit': d})
                    continue
                copies[key][r['id']] = c
    if not runs:
        raise RuntimeError(f'no n16i cell results under {exchanges}')
    for (judge, ref), v in refs.items():
        copies[(judge, 'n16g-' + ref)] = v
    rows, metrics = [], {'cells_read': len(runs), 'duplicate_items': len(conflicts),
                         'duplicate_max_abs_dlogit': max([c['max_abs_dlogit'] for c in conflicts], default=0.0)}
    for (judge, cell), cp in sorted(copies.items()):
        sub = {k: cp[k] for k in subset if k in cp}
        row = {'judge': judge, 'cell': cell, 'items': len(cp), 'subset_items': len(sub)}
        for scope, data in (('full', cp if len(cp) == len(order) else None), ('subset', sub if len(sub) == SUBSET else None)):
            if data is None:
                continue
            for k, v in C.prevalence(data).items():
                if k != 'items':
                    row[f'{scope}_{k}'] = v
            for ref in ('n16g-cpu-hf-fp32', 'n16g-h100-hf-bf16'):
                if (judge, ref) in copies and cell != ref:
                    c = C.compare(data, copies[(judge, ref)])
                    for k in ('max_abs_dP_avg', 'mean_abs_dP_avg', 'max_abs_dlogit', 'flips_no_condorcet', 'flips_status_band', 'flips_cycle_band', 'matches_within_1e-3'):
                        row[f'{scope}_vs_{ref}_{k}'] = c[k]
        rows.append(row)
        s = SHORT.get(judge, judge.replace('/', '_'))
        for k, v in row.items():
            if isinstance(v, (int, float)) and k not in ('items',):
                metrics[f"{s}__{cell.replace('-', '_')}__{k}"] = v
    # Cross-cell comparisons on the subset.
    pairs = [('vllm-fp32', 'hf-fp32', 'engine_at_fp32'), ('vllm-bf16', 'hf-bf16', 'engine_at_bf16'),
             ('hf-bf16-head32', 'hf-fp32', 'bf16_forward_fp32_head_vs_fp32'), ('hf-fp32', 'n16g-cpu-hf-fp32', 'h100_vs_cpu_fp32'),
             ('hf-bf16', 'n16g-h100-hf-bf16', 'control_rerun_vs_n16g_bf16'), ('hf-fp32-trace', 'vllm-bf16-think', 'think_readout_fp32_vs_vllm_bf16')]
    cross = []
    for x, y, label in pairs:
        for judge in SHORT:
            if (judge, x) in copies and (judge, y) in copies:
                c = C.compare(copies[(judge, x)], copies[(judge, y)])
                if c:
                    cross.append({'judge': judge, 'comparison': label, 'this': x, 'ref': y, **c})
                    for k in ('max_abs_dP_avg', 'mean_abs_dP_avg', 'flips_no_condorcet', 'matches_within_1e-3', 'items'):
                        metrics[f'{SHORT[judge]}__{label}__{k}'] = c[k]
    # p16i1 and the per-judge dtype gap at 160 items.
    for judge in ('Qwen/Qwen3.5-0.8B', 'Qwen/Qwen3.5-2B', 'Qwen/Qwen3.5-4B', 'Qwen/Qwen3.5-9B', 'Qwen/Qwen3.5-27B'):
        bf = copies.get((judge, 'n16g-h100-hf-bf16'))
        fp = copies.get((judge, 'hf-fp32'))
        src = 'h100-hf-fp32'
        if fp is None or len(fp) < len(order):
            fp = copies.get((judge, 'n16g-cpu-hf-fp32')); src = 'cpu-hf-fp32'
        if bf and fp and len(bf) == len(fp) == len(order):
            gap = C.prevalence(bf)['share_no_condorcet'] - C.prevalence(fp)['share_no_condorcet']
            metrics[f'bf16_vs_fp32_prevalence_gap_{SHORT[judge]}'] = gap
            metrics[f'bf16_vs_fp32_prevalence_gap_{SHORT[judge]}_fp32_source'] = src
    # Thinking on minus off, same engine and dtype.
    for judge in SHORT:
        on, off = copies.get((judge, 'vllm-bf16-think')), copies.get((judge, 'vllm-bf16'))
        if on and off:
            ids = sorted(set(on) & set(off))
            metrics[f'{SHORT[judge]}__think_minus_off_vllm_bf16'] = C.prevalence(on, ids)['share_no_condorcet'] - C.prevalence(off, ids)['share_no_condorcet']
            metrics[f'{SHORT[judge]}__think_minus_off_vllm_bf16_items'] = len(ids)
        on32 = copies.get((judge, 'hf-fp32-trace'))
        off32 = copies.get((judge, 'hf-fp32')) if (judge, 'hf-fp32') in copies and len(copies[(judge, 'hf-fp32')]) == len(order) else copies.get((judge, 'n16g-cpu-hf-fp32'))
        if on32 and off32:
            ids = sorted(set(on32) & set(off32))
            metrics[f'{SHORT[judge]}__think_minus_off_fp32_readout'] = C.prevalence(on32, ids)['share_no_condorcet'] - C.prevalence(off32, ids)['share_no_condorcet']
            metrics[f'{SHORT[judge]}__think_minus_off_fp32_readout_items'] = len(ids)
    keys = sorted({k for r in rows for k in r})
    with (out / 'n16i_cells.csv').open('w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=keys); w.writeheader(); w.writerows(rows)
    ck = sorted({k for r in cross for k in r})
    with (out / 'n16i_cross.csv').open('w', newline='') as h:
        w = csv.DictWriter(h, fieldnames=ck); w.writeheader(); w.writerows(cross)
    (out / 'n16i_runs.json').write_text(json.dumps({'runs': runs, 'conflicts': conflicts}, indent=2))
    try:
        figure(rows, out)
    except Exception as e:  # noqa: BLE001
        print('figure failed:', e, flush=True)
    metrics.setdefault('bf16_vs_fp32_prevalence_gap_0p8b', None)
    metrics['vllm_bf16_items_0p8b'] = len(copies.get(('Qwen/Qwen3.5-0.8B', 'vllm-bf16'), {}))
    state = {'scoring_unit': 'judges, each over all 160 MT items; share_no_condorcet on the order-averaged probability matrix, tol 1e-8',
             'subset': subset, 'cells': rows, 'runs': runs}
    (out / 'n16i_result.json').write_text(json.dumps({'metrics': metrics, 'state': state}, indent=2, default=str))
    print(json.dumps({k: v for k, v in metrics.items() if 'gap' in k or 'think_minus' in k or 'engine_at' in k}, indent=1), flush=True)
    return metrics, state, copies


def figure(rows, out):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    cells = ['n16g-cpu-hf-fp32', 'hf-fp32', 'vllm-fp32', 'hf-bf16-head32', 'hf-bf16', 'n16g-h100-hf-bf16', 'vllm-bf16']
    colors = ['#000000', '#0072B2', '#56B4E9', '#009E73', '#E69F00', '#D55E00', '#CC79A7']
    judges = [j for j in SHORT if any(r['judge'] == j for r in rows)]
    fig, ax = plt.subplots(figsize=(7.5, 3.2)); w = .8 / len(cells)
    for k, (cell, col) in enumerate(zip(cells, colors)):
        ys = []
        for j in judges:
            r = next((r for r in rows if r['judge'] == j and r['cell'] == cell), None)
            ys.append(r.get('subset_share_no_condorcet', np.nan) if r else np.nan)
        ax.bar(np.arange(len(judges)) + (k - len(cells) / 2) * w + w / 2, ys, w, label=cell, color=col)
    ax.set_xticks(range(len(judges))); ax.set_xticklabels([j.split('/')[-1] for j in judges], rotation=20)
    ax.set_ylabel('share without Condorcet winner\n(24-item subset, strict)'); ax.legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(out / 'n16i_precision_cells.png', dpi=200); fig.savefig(out / 'n16i_precision_cells.pdf')



