"""n16i cell: one (judge, engine, dtype, readout) copy of the R5 MT-Bench thinking-off judge, scored on a shard of items.

Same frozen panel (sim/n16/items.json), same pairwise prompt (sim/n16/scorer.render), same Qwen3.5 chat template
with enable_thinking=False (prompt ends '<think>\\n\\n</think>\\n\\n'), same A/B readout at the answer slot.
Engines:
  hf    transformers 5.24.1, sim.n16g.judge.Judge on cuda (TF32 off), dtype float32 or bfloat16. --head32 keeps the
        bf16 forward but recomputes the lm_head projection of the (bf16) last hidden state in float32.
  vllm  vLLM 0.25.1, dtype float32 or bfloat16, one greedy step with top-100 raw log-probabilities (as sim/n16g/think.py
        --no-think); log P(A) - log P(B) = logit(A) - logit(B).
--mode trace: thinking-ON readout re-scored from the saved n16g vLLM traces (prompt with enable_thinking=True + trace +
        '</think>\\n\\n', exactly as think.py closes it), so the trace is held fixed and only the readout numerics change.
Tokenization is the same tokenizer.encode(text, add_special_tokens=False) in every cell; prompt_sha256 hashes all token
ids of the shard so cells can be checked for identical prompts.
Outputs: matrices.jsonl (sim/n16 make_record), pairs.jsonl (compact d values), result.json with comparisons against the
CPU fp32 copy and the n16g H100 HF bf16 copy (sim/n16i/refs.jsonl.gz), and the same files under --exchange/<run id>/
for the final read.
"""
import argparse, hashlib, json, math, os, time
from itertools import combinations
from pathlib import Path
import numpy as np

TOPK = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--judge', required=True); ap.add_argument('--engine', choices=['hf', 'vllm'], required=True)
    ap.add_argument('--dtype', choices=['float32', 'bfloat16'], required=True); ap.add_argument('--head32', action='store_true')
    ap.add_argument('--mode', choices=['off', 'trace'], default='off'); ap.add_argument('--trace-stores', default='')
    ap.add_argument('--start', type=int, default=0); ap.add_argument('--count', type=int, default=24)
    ap.add_argument('--tp', type=int, default=1); ap.add_argument('--eager', action='store_true')
    ap.add_argument('--gpu-mem', type=float, default=0.88); ap.add_argument('--max-num-seqs', type=int, default=None)
    ap.add_argument('--exchange', default='')
    a = ap.parse_args(); t0 = time.time()
    cell = f"{a.engine}-{'bf16' if a.dtype == 'bfloat16' else 'fp32'}{'-head32' if a.head32 else ''}{'-trace' if a.mode == 'trace' else ''}"
    out = Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)

    def progress(f, m):
        with (out / 'progress.jsonl').open('a') as h:
            h.write(json.dumps({'fraction': f, 'metrics': m}) + '\n')
    progress(0, {'phase': 'imports', 'cell': cell})
    from sim.n16.check import tests; tests()
    from sim.n16i import compare as C; assert C.self_test()
    from sim.n16 import scorer as base
    from sim.n16.run import make_record
    raw = Path('sim/n16/items.json').read_bytes(); manifest = json.loads(raw); mhash = hashlib.sha256(raw).hexdigest()
    items = [x for x in manifest['items'] if x['dataset'] == 'mt'][a.start:a.start + a.count]
    if len(items) != a.count:
        raise ValueError('Shard extends beyond frozen panel')
    meta = json.loads(Path('sim/n16/judges.json').read_text())[a.judge]; rev = meta['revision']
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.judge, revision=rev, token=False, trust_remote_code=False)
    ab = [tok.encode(x, add_special_tokens=False) for x in ('A', 'B')]
    assert all(len(x) == 1 for x in ab) and ab[0] != ab[1], ab
    A, B = ab[0][0], ab[1][0]

    def template(item, x, y, thinking):
        t = tok.apply_chat_template([{'role': 'user', 'content': base.render(item, x, y)}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=thinking)
        tail = '<think>\n' if thinking else '<think>\n\n</think>\n\n'
        if not t.endswith(tail):
            raise RuntimeError(f'unexpected generation prompt tail: {t[-60:]!r}')
        return t

    traces = {}; trace_dups = 0
    if a.mode == 'trace':
        import fsspec
        want = {it['id'] for it in items}
        for store in [s for s in a.trace_stores.split(',') if s]:
            with fsspec.open(store.rstrip('/') + '/keep/run/traces.jsonl', 'r') as h:
                for line in h:
                    r = json.loads(line)
                    if r['item'] in want:
                        k = (r['item'], r['i'], r['j'], r['order'])
                        # think.py appends; a resumed attempt rescored unsaved items, and its matrices use the latest line.
                        trace_dups += int(k in traces)
                        traces[k] = r
        need = len(items) * 30
        if len(traces) != need:
            raise RuntimeError(f'found {len(traces)} of {need} traces for this shard')
    tasks = []
    for item in items:
        for i, j in combinations(range(len(item['models'])), 2):
            for order, (x, y) in enumerate(((i, j), (j, i))):
                if a.mode == 'off':
                    text = template(item, x, y, False)
                else:
                    tr = traces[(item['id'], i, j, order)]; s = tr['score']
                    text = template(item, x, y, True) + tr['trace'] + ('\n' if s['cap_hit'] and not tr['trace'].endswith('\n') else '') + '</think>\n\n'
                ids = tok.encode(text, add_special_tokens=False)
                tasks.append({'item': item['id'], 'i': i, 'j': j, 'order': order, 'ids': ids})
    h_all = hashlib.sha256(json.dumps([t['ids'] for t in tasks]).encode()).hexdigest()
    h_item = {}
    for t in tasks:
        h_item.setdefault(t['item'], []).append(t['ids'])
    h_item = {k: hashlib.sha256(json.dumps(v).encode()).hexdigest()[:16] for k, v in h_item.items()}
    progress(.02, {'phase': 'load_model', 'tasks': len(tasks), 'prompt_sha256': h_all})

    import torch
    scores = {}; extra = {}
    if a.engine == 'hf':
        from sim.n16g.judge import Judge
        judge = Judge(a.judge, backend='cuda', threads=8, dtype=a.dtype)
        if judge.tokenizer.encode('A', add_special_tokens=False)[0] != A:
            raise RuntimeError('tokenizer mismatch')
        if a.head32:
            head = judge.model.get_output_embeddings()
            w32 = head.weight.detach().float()
            b32 = None if getattr(head, 'bias', None) is None else head.bias.detach().float()

            def hook(mod, inp, outp):
                return torch.nn.functional.linear(inp[0].float(), w32, b32)
            head.register_forward_hook(hook)
        extra['control'] = judge.control() if a.mode == 'off' else None
        if extra['control'] is not None and extra['control']['correct_response_probability'] <= .5:
            raise RuntimeError(f"factual control failed: {extra['control']}")
        extra['meta'] = {k: v for k, v in judge.prompt_meta.items() if k not in ('chat_template', 'instruction')}
        load_s = time.time() - t0
        for n, t in enumerate(tasks):
            s = judge.score_ids(t['ids'])
            scores[(t['item'], t['i'], t['j'], t['order'])] = {'logit_a': s['logit_a'], 'logit_b': s['logit_b'], 'p_a': s['p_a'], 'ab_mass': s['ab_mass'], 'tokens': s['tokens']}
            if n % 60 == 59:
                progress(.05 + .9 * (n + 1) / len(tasks), {'scored': n + 1})
        devices = torch.cuda.device_count()
    else:
        import vllm
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        max_len = max(len(t['ids']) for t in tasks) + 16
        kw = dict(model=a.judge, revision=rev, tokenizer_revision=rev, dtype=a.dtype, tensor_parallel_size=a.tp, seed=0,
                  max_model_len=max_len, enable_prefix_caching=True, gpu_memory_utilization=a.gpu_mem, max_logprobs=TOPK,
                  limit_mm_per_prompt={'image': 0, 'video': 0}, trust_remote_code=False, enforce_eager=a.eager)
        if a.max_num_seqs:
            kw['max_num_seqs'] = a.max_num_seqs
        try:
            llm = LLM(**kw, gdn_prefill_backend='triton'); gdn = 'triton'
        except TypeError:
            llm = LLM(**kw); gdn = 'default'
        load_s = time.time() - t0
        extra['meta'] = {'vllm': vllm.__version__, 'gdn_prefill_backend': gdn, 'attention_backend_env': os.environ.get('VLLM_ATTENTION_BACKEND'),
                         'max_model_len': max_len, 'tp': a.tp, 'enforce_eager': a.eager}
        reads = llm.generate([TokensPrompt(prompt_token_ids=t['ids']) for t in tasks],
                             SamplingParams(max_tokens=1, temperature=0.0, logprobs=TOPK), use_tqdm=False)
        cens = 0
        for t, r in zip(tasks, reads):
            lp = r.outputs[0].logprobs[0]; floor = min(v.logprob for v in lp.values())
            la = lp[A].logprob if A in lp else floor; lb = lp[B].logprob if B in lp else floor
            cens += int(A not in lp or B not in lp)
            scores[(t['item'], t['i'], t['j'], t['order'])] = {'logit_a': la, 'logit_b': lb, 'p_a': 1 / (1 + math.exp(-(la - lb))),
                                                                 'ab_mass': math.exp(la) + math.exp(lb), 'tokens': len(t['ids'])}
        extra['censored_share'] = cens / len(tasks)
        devices = torch.cuda.device_count()
    score_s = time.time() - t0 - load_s
    for s in scores.values():
        if not all(math.isfinite(s[k]) for k in ('logit_a', 'logit_b', 'p_a')):
            raise ValueError('nonfinite score')

    copy, records, stat_fail = {}, [], 0
    with (out / 'pairs.jsonl').open('w') as hp, (out / 'matrices.jsonl').open('w') as hm:
        for item in items:
            prs = [{'i': i, 'j': j, 'first': scores[(item['id'], i, j, 0)], 'reverse': scores[(item['id'], i, j, 1)]}
                   for i, j in combinations(range(len(item['models'])), 2)]
            c = {'ij': [[p['i'], p['j']] for p in prs], 'd_first': [p['first']['logit_a'] - p['first']['logit_b'] for p in prs],
                 'd_reverse': [p['reverse']['logit_a'] - p['reverse']['logit_b'] for p in prs],
                 'ab_mass_first': [p['first']['ab_mass'] for p in prs], 'ab_mass_reverse': [p['reverse']['ab_mass'] for p in prs]}
            copy[item['id']] = c
            hp.write(json.dumps({'id': item['id'], 'judge': a.judge, 'cell': cell, 'prompt_sha256_item': h_item[item['id']], **c}) + '\n')
            try:
                rec = make_record(item, prs); records.append(rec); hm.write(json.dumps(rec) + '\n')
            except Exception as e:  # noqa: BLE001  (exact lottery can assert on rare matrices; flags come from compare.py)
                stat_fail += 1; print(f'make_record failed on {item["id"]}: {type(e).__name__}: {e}', flush=True)

    refs = C.load_refs()
    metrics = {'cell': cell, 'judge': a.judge, 'items': len(copy), 'prompt_sha256': h_all, 'make_record_failures': stat_fail}
    metrics.update({f'this_{k}': v for k, v in C.prevalence(copy).items() if k != 'items'})
    metrics.update({f'this_logit_average_{k}': v for k, v in C.prevalence(copy, view='logit_average').items() if k != 'items'})
    mass = [m for c in copy.values() for m in c['ab_mass_first'] + c['ab_mass_reverse']]
    metrics.update({'ab_mass_median': float(np.median(mass)), 'ab_mass_min': float(np.min(mass)),
                    'ab_mass_share_below_0.5': float(np.mean(np.array(mass) < .5))})
    comps = {}
    for ref in ('cpu-hf-fp32', 'h100-hf-bf16'):
        if (a.judge, ref) in refs and a.mode == 'off':
            comps[ref] = C.compare(copy, refs[(a.judge, ref)])
    if a.mode == 'trace':
        vref = {}
        for item in items:
            prs = [(i, j) for i, j in combinations(range(len(item['models'])), 2)]
            g = lambda i, j, o: traces[(item['id'], i, j, o)]['score']
            vref[item['id']] = {'ij': [list(p) for p in prs], 'd_first': [g(i, j, 0)['logit_a'] - g(i, j, 0)['logit_b'] for i, j in prs],
                                'd_reverse': [g(i, j, 1)['logit_a'] - g(i, j, 1)['logit_b'] for i, j in prs]}
        comps['h100-vllm-bf16-think-readout'] = C.compare(copy, vref)
        metrics['trace_duplicate_lines'] = trace_dups
        metrics['trace_censored_share_vllm'] = float(np.mean([t['score'].get('censored', False) for t in traces.values()]))
    for ref, c in comps.items():
        if c:
            metrics.update({f"vs_{ref.replace('-', '_')}_{k}": v for k, v in c.items()})
    if records:
        st = [r['stats']['average'] for r in records]
        kappa = float(np.mean([r['stats']['logit_average']['cyclic_share_kappa'] for r in records]))
        metrics['cyclic_share_kappa'] = kappa
        metrics['human_majority_agreement'] = float(np.mean([y for r in records for y in r['human_agreements']]))
    metrics['seconds_per_item'] = score_s / len(items); metrics['load_seconds'] = load_s
    if extra.get('control'):
        metrics['control_correct_probability'] = extra['control']['correct_response_probability']
    if 'censored_share' in extra:
        metrics['vllm_censored_share'] = extra['censored_share']
    state = {'cell': cell, 'judge': a.judge, 'revision': rev, 'engine': a.engine, 'dtype': a.dtype, 'head32': a.head32, 'mode': a.mode,
             'start': a.start, 'count': a.count, 'manifest_sha256': mhash, 'prompt_sha256': h_all, 'prompt_sha256_items': h_item,
             'exploitability_E0': float(np.mean([s['exploitability_E0'] for s in st])) if records else None,
             'regularized_gap_Etau': float(np.mean([s['regularized_gap_Etau'] for s in st])) if records else None,
             'cyclic_share_kappa': metrics.get('cyclic_share_kappa'), 'max_real_eigenvalue': None, 'oscillation_amplitude': None,
             'gpus': [torch.cuda.get_device_name(i) for i in range(devices)], 'torch': torch.__version__,
             'meta': extra.get('meta'), 'comparisons': comps, 'node': os.environ.get('LOOP_NODE'), 'run': os.environ.get('LOOP_RUN_ID'),
             'trace_stores': a.trace_stores or None, 'wall_seconds': time.time() - t0}
    res = {'metrics': metrics, 'state': state, 'cost': devices * (time.time() - t0) / 3600, 'tracking_url': None}
    (out / 'result.json').write_text(json.dumps(res, indent=2, default=str))
    if a.mode == 'trace':
        with (out / 'think_ref_pairs.jsonl').open('w') as h:
            for k, c in vref.items():
                h.write(json.dumps({'id': k, 'judge': a.judge, 'cell': 'vllm-bf16-think', **c}) + '\n')
    if a.exchange:
        root = f"{a.exchange.rstrip('/')}/{os.environ.get('LOOP_RUN_ID', 'local')}"
        try:
            import fsspec
            names = ['pairs.jsonl'] + (['think_ref_pairs.jsonl'] if a.mode == 'trace' else []) + ['result.json']
            for name in names:  # result.json last: the read takes a run only once its result.json exists
                with fsspec.open(f'{root}/{name}', 'w') as h:
                    h.write((out / name).read_text())
            res['metrics']['exchange_written'] = 1.0
            print('n16i exchange written:', root, flush=True)
        except Exception as e:  # noqa: BLE001
            res['metrics']['exchange_written'] = 0.0
            print(f'N16I EXCHANGE WRITE FAILED ({root}): {type(e).__name__}: {e}; the read must fetch keep/run instead', flush=True)
        (out / 'result.json').write_text(json.dumps(res, indent=2, default=str))
    progress(1, {k: v for k, v in metrics.items() if isinstance(v, (int, float))})
    print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
