"""n16g entry: sim.n16.run.main() with the n16g Judge (Qwen3.5 ladder, thinking off, transformers 5.24.1; cuda or cpu).

Extra flags (removed before sim.n16.run parses argv):
  --n16g-diagnostics   also record the free-generation check of the assistant prefix (cheap, 4 forwards)
All arms add ab_mass statistics (share of next-token probability on 'A' or 'B' at the readout position)
to metrics, read back from raw pairs, since a wrong prefix shows up there first.
"""
import json, os, sys
from pathlib import Path
import numpy as np


def main():
    diag = '--n16g-diagnostics' in sys.argv
    if diag:
        sys.argv.remove('--n16g-diagnostics')
    out = Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)
    from sim.n16e.entry import probe_store
    store = probe_store()
    from sim.n16 import run
    from sim.n16g.judge import Judge
    holder = {}

    class Recording(Judge):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            holder['judge'] = self
            if diag:
                d = self.diagnostics()
                holder['diag'] = d
                (out / 'diagnostics.json').write_text(json.dumps(d, indent=2))
                print('n16g diagnostics:', json.dumps(d), flush=True)

    run.Judge = Recording
    run.main()
    res = json.loads((out / 'result.json').read_text())
    j = holder['judge']
    records = [json.loads(x) for x in (out / 'matrices.jsonl').read_text().splitlines() if x.strip()]
    mass = [p[o]['ab_mass'] for r in records for p in r['pairs'] for o in ('first', 'reverse')]
    if mass:
        res['metrics']['ab_mass_median'] = float(np.median(mass))
        res['metrics']['ab_mass_min'] = float(np.min(mass))
        res['metrics']['ab_mass_share_below_0.5'] = float(np.mean(np.array(mass) < 0.5))
    ctrl = json.loads((out / 'control.json').read_text())
    res['metrics']['control_ab_mass'] = float(min(ctrl['first']['ab_mass'], ctrl['reverse']['ab_mass']))
    # Prediction metrics (p16g1, p16g2) are defined only at the judge level, in the final read
    # (sim/n16g/read.py, all shards pooled). A shard reports them as null.
    res['metrics'].setdefault('share_no_condorcet_largest_judge', None)
    res['metrics'].setdefault('size_prevalence_spearman', None)
    res['metrics']['native_transformers_support'] = 1.0
    res['metrics']['clean_load'] = 1.0
    for k in ('kind', 'model_type', 'native_transformers_class', 'transformers', 'torch', 'param_dtypes',
              'loading_info', 'nvidia_smi', 'assistant_prefix', 'enable_thinking', 'generation_prompt_tail', 'fast_linear_attention_kernels', 'param_count'):
        res['state'][k] = j.prompt_meta.get(k)
    res['state']['checkpoint_store'] = store
    res['state']['n16g_note'] = ('Qwen3.5 ladder (n16g). Prevalence per judge must be pooled over all 160 MT items '
                                 'from every shard; never a median over arms.')
    if 'diag' in holder:
        res['state']['diagnostics'] = holder['diag']
        first = holder['diag']['free_greedy_top5_per_step'][0][0]
        res['metrics']['diag_first_token_is_A'] = float(first[0] == 'A')
        res['metrics']['diag_first_token_prob'] = float(first[1])
    (out / 'result.json').write_text(json.dumps(res, indent=2, default=str))
    with (out / 'progress.jsonl').open('a') as h:
        h.write(json.dumps({'fraction': 1.0, 'metrics': {k: v for k, v in res['metrics'].items() if isinstance(v, (int, float))}}) + '\n')
    print(json.dumps(res['metrics']), flush=True)


if __name__ == '__main__':
    main()
