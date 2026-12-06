"""n16i check (CPU, no model): run the comparison code on the two existing copies of each small judge
(n16g H100 HF bf16 and CPU HF fp32, sim/n16i/refs.jsonl.gz) and reproduce their known prevalences
(theory.md R-R5: 0.8B 0.431 vs 0.100, 2B 0.256 vs 0.169, 4B 0.125 vs 0.069). Also reports the exact-tie
share and the no-weak-winner share for each copy, which test the bf16 logit-quantization mechanism
without any new compute.
"""
import json, os
from pathlib import Path
from sim.n16i import compare as C
from sim.n16i.read import SHORT


def main():
    out = Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)
    assert C.self_test()
    refs = C.load_refs(); metrics = {}
    order = [x['id'] for x in json.loads(Path('sim/n16/items.json').read_text())['items'] if x['dataset'] == 'mt']
    for (judge, ref), cp in sorted(refs.items()):
        s = SHORT[judge]; tag = ref.replace('-', '_')
        for scope, ids in (('full', order), ('subset', order[:24])):
            for k, v in C.prevalence(cp, ids).items():
                if k != 'items':
                    metrics[f'ref_{s}_{tag}_{scope}_{k}'] = v
            if ref == 'h100-hf-bf16' and (judge, 'cpu-hf-fp32') in refs:
                c = C.compare({i: cp[i] for i in ids}, refs[(judge, 'cpu-hf-fp32')])
                for k, v in c.items():
                    metrics[f'{s}_bf16_vs_cpu_fp32_{scope}_{k}'] = v
    metrics['bf16_vs_fp32_prevalence_gap_0p8b_existing'] = metrics['0p8b_bf16_vs_cpu_fp32_full_prevalence_gap_this_minus_ref']
    state = {'exploitability_E0': None, 'regularized_gap_Etau': None, 'max_real_eigenvalue': None, 'oscillation_amplitude': None,
             'cyclic_share_kappa': None, 'note': 'existing copies only; no model run'}
    (out / 'result.json').write_text(json.dumps({'metrics': metrics, 'state': state, 'cost': 0.0, 'tracking_url': None}, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if 'share_no_condorcet' in k or 'exact_tie' in k or 'gap' in k or 'max_abs_dP_avg' in k}, indent=1))


if __name__ == '__main__':
    main()
