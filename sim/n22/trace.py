"""Eight-trace logit-mean judge: reuse n16g seed zero; generate seeds 1..7.

Preserves pinned revisions, templates, cap and sampling settings. A/B censoring
fails the arm. Correctly oriented logits are averaged over traces and orders.
Raw new traces and the baseline run id are retained for reconstruction.
"""
import argparse, hashlib, json, math, os, time
from itertools import combinations
from pathlib import Path
import numpy as np

SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0)
TOPK = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--judge', required=True); ap.add_argument('--dataset', default='mt')
    ap.add_argument('--start', type=int, default=0); ap.add_argument('--count', type=int, default=10)
    ap.add_argument('--tp', type=int, default=1); ap.add_argument('--max-think', type=int, default=4096)
    ap.add_argument('--chunk', type=int, default=5); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gpu-mem', type=float, default=0.88)
    ap.add_argument('--max-num-seqs', type=int, default=None, help='cap concurrent sequences (27B on one H100 has 371 Mamba cache blocks, r9221)')
    ap.add_argument('--eager', action='store_true', help='enforce_eager: no torch.compile, so no fused FlashInfer all-reduce (needs nvcc) under TP>1')
    ap.add_argument('--no-think', action='store_true', help='control: thinking-off prompt, no trace; vLLM readout only')
    a = ap.parse_args(); t0 = time.time()
    if a.no_think or a.seed != 0: raise ValueError('n22 uses thinking on, trace seeds 0..7')
    out = Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)

    def progress(f, m):
        with (out / 'progress.jsonl').open('a') as h:
            h.write(json.dumps({'fraction': f, 'metrics': m}) + '\n')
    progress(0, {'phase': 'imports'})
    from sim.n16.check import tests; tests()
    from sim.n22.robustness import find_group, read_group, combine_trace_pairs, flags, PREDICTIONS
    from sim.n16 import scorer as base
    from sim.n16.run import make_record, summarize
    from sim.n16e.entry import probe_store
    store = probe_store()
    from sim.n16.checkpoint import open_store
    raw = Path('sim/n16/items.json').read_bytes(); manifest = json.loads(raw); mhash = hashlib.sha256(raw).hexdigest()
    items = [x for x in manifest['items'] if x['dataset'] == a.dataset][a.start:a.start + a.count]
    if len(items) != a.count:
        raise ValueError('Shard extends beyond frozen panel')
    baseline, provenance = read_group(find_group(a.judge, 'on'), [it['id'] for it in items])
    if len(baseline) != len(items): raise RuntimeError('Missing saved single traces')
    (out / 'baseline-provenance.json').write_text(json.dumps(provenance, indent=2))
    meta = json.loads(Path('sim/n16/judges.json').read_text())[a.judge]; rev = meta['revision']
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.judge, revision=rev, token=False, trust_remote_code=False)
    ab = [tok.encode(x, add_special_tokens=False) for x in ('A', 'B')]
    if any(len(x) != 1 for x in ab) or ab[0] == ab[1]:
        raise ValueError(f'A/B must be distinct single tokens: {ab}')
    A, B = ab[0][0], ab[1][0]

    def prompt_text(item, i, j):
        t = tok.apply_chat_template([{'role': 'user', 'content': base.render(item, i, j)}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=not a.no_think)
        if a.no_think:
            assert t.endswith('<think>\n\n</think>\n\n'), t[-40:]
            return t
        if not t.endswith('<think>\n'):
            raise RuntimeError(f'thinking-on prompt does not open a think block: {t[-40:]!r}')
        return t
    tasks = []
    for item in items:
        for i, j in combinations(range(len(item['models'])), 2):
            for order, (x, y) in enumerate(((i, j), (j, i))):
                text = prompt_text(item, x, y)
                for trace_index in range(1, 8):
                    key = f'{trace_index}|{a.judge}|{item["id"]}|{i}|{j}|{order}'
                    tasks.append({'item': item['id'], 'i': i, 'j': j, 'order': order, 'text': text,
                                  'trace_index': trace_index, 'n_prompt': len(tok.encode(text, add_special_tokens=False)),
                                  'seed': int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)})
    max_len = max(t['n_prompt'] for t in tasks) + a.max_think + 64
    identity = {'mode': 'n22_eight_trace_logit_mean_v1', 'judge': a.judge, 'revision': rev, 'manifest': mhash, 'dataset': a.dataset,
                'start': a.start, 'count': a.count, 'max_think': a.max_think, 'seed': a.seed, 'sampling': SAMPLING, 'topk': TOPK}
    saved, save = open_store(identity); records = saved['records']; done = {r['id'] for r in records}
    (out / 'matrices.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    progress(.02, {'phase': 'load_model', 'max_model_len': max_len, 'resumed_items': len(done)})

    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    kw = dict(model=a.judge, revision=rev, tokenizer_revision=rev, dtype='bfloat16', tensor_parallel_size=a.tp,
              seed=a.seed, max_model_len=max_len, enable_prefix_caching=True, gpu_memory_utilization=a.gpu_mem,
              max_logprobs=TOPK, limit_mm_per_prompt={'image': 0, 'video': 0}, trust_remote_code=False,
              enforce_eager=a.eager)
    if a.max_num_seqs:
        kw['max_num_seqs'] = a.max_num_seqs
    try:
        llm = LLM(**kw, gdn_prefill_backend='triton')
        gdn = 'triton'
    except TypeError:
        llm = LLM(**kw); gdn = 'default'
    load_s = time.time() - t0
    think_end = '</think>'
    traces_path = out / 'traces.jsonl'
    stats = {'trace_tokens': [], 'cap_hit': [], 'censored': [], 'ab_mass': [], 'gen_tokens': 0, 'gen_seconds': 0.}
    todo = [it for it in items if it['id'] not in done]
    for c0 in range(0, len(todo), a.chunk):
        chunk = todo[c0:c0 + a.chunk]; ids = {it['id'] for it in chunk}
        ct = [t for t in tasks if t['item'] in ids]
        g0 = time.time()
        gens = [] if a.no_think else llm.generate([TokensPrompt(prompt_token_ids=tok.encode(t['text'], add_special_tokens=False)) for t in ct],
                            [SamplingParams(max_tokens=a.max_think, stop=[think_end], seed=t['seed'], skip_special_tokens=False, **SAMPLING) for t in ct],
                            use_tqdm=False)
        answer_ids = []
        if a.no_think:
            for t in ct:
                t.update(trace='', trace_tokens=0, cap_hit=False, finish='none')
                answer_ids.append(tok.encode(t['text'], add_special_tokens=False))
        for t, g in zip(ct, gens):
            o = g.outputs[0]
            cap = o.finish_reason == 'length'
            trace = o.text.split(think_end)[0]
            t['trace'] = trace; t['trace_tokens'] = len(o.token_ids); t['cap_hit'] = bool(cap); t['finish'] = o.finish_reason
            closed = t['text'] + trace + ('\n' if cap and not trace.endswith('\n') else '') + think_end + '\n\n'
            answer_ids.append(tok.encode(closed, add_special_tokens=False))
            stats['gen_tokens'] += len(o.token_ids)
        reads = llm.generate([TokensPrompt(prompt_token_ids=x) for x in answer_ids],
                             [SamplingParams(max_tokens=1, temperature=0.0, logprobs=TOPK, seed=t['seed']) for t in ct], use_tqdm=False)
        stats['gen_seconds'] += time.time() - g0
        scores = {}
        for t, x, r in zip(ct, answer_ids, reads):
            o = r.outputs[0]; lp = o.logprobs[0]
            floor = min(v.logprob for v in lp.values())
            la = lp[A].logprob if A in lp else floor; lb = lp[B].logprob if B in lp else floor
            cens = (A not in lp) or (B not in lp)
            if cens: raise RuntimeError('A/B logit absent from readout; no censored substitution permitted')
            top = o.token_ids[0]
            pa = 1 / (1 + math.exp(-(la - lb)))
            s = {'p_a': pa, 'logit_a': la, 'logit_b': lb, 'ab_mass': math.exp(la) + math.exp(lb), 'tokens': len(x), 'seconds': 0.0,
                 'trace_tokens': t['trace_tokens'], 'cap_hit': t['cap_hit'], 'finish': t['finish'], 'censored': cens,
                 'verdict': 'A' if la > lb else ('B' if lb > la else 'tie'), 'top_token': tok.decode([top]), 'seed': t['seed']}
            if not all(math.isfinite(v) for v in (pa, la, lb)):
                raise ValueError('Nonfinite thinking-on score')
            scores[(t['item'], t['i'], t['j'], t['order'], t['trace_index'])] = s
            stats['trace_tokens'].append(t['trace_tokens']); stats['cap_hit'].append(t['cap_hit'])
            stats['censored'].append(cens); stats['ab_mass'].append(s['ab_mass'])
        with traces_path.open('a') as h:
            for t in ct:
                h.write(json.dumps({'item': t['item'], 'i': t['i'], 'j': t['j'], 'order': t['order'], 'trace_index': t['trace_index'], 'seed': t['seed'],
                                    'trace': t['trace'], 'score': scores[(t['item'], t['i'], t['j'], t['order'], t['trace_index'])]}) + '\n')
        for item in chunk:
            all_pairs = [baseline[item['id']]['pairs']]
            for trace_index in range(1, 8):
                all_pairs.append([{'i': i, 'j': j, 'first': scores[(item['id'], i, j, 0, trace_index)],
                                   'reverse': scores[(item['id'], i, j, 1, trace_index)]}
                                  for i, j in combinations(range(len(item['models'])), 2)])
            pairs = combine_trace_pairs(all_pairs)
            rec = make_record(item, pairs)
            rec.update(thinking=True, trace_count=8, baseline_run=baseline[item['id']]['source_run'],
                       baseline_flags=flags(baseline[item['id']]['matrices']['logit_average']))
            probability_pairs = [{'i': p['i'], 'j': p['j'],
                                  'first': dict(p['first'], p_a=p['first']['trace_probability_mean']),
                                  'reverse': dict(p['reverse'], p_a=p['reverse']['trace_probability_mean'])} for p in pairs]
            from sim.n16.analysis import order_matrices
            rec['trace_probability_average'] = order_matrices(len(item['models']), [(p['i'],p['j'],p['first']['p_a'],p['reverse']['p_a']) for p in probability_pairs])[2].tolist()
            records.append(rec)
            with (out / 'matrices.jsonl').open('a') as h:
                h.write(json.dumps(rec) + '\n')
        save(records, [])
        m = summarize(records)
        m.update({'cap_hit_share': float(np.mean(stats['cap_hit'])), 'trace_tokens_median': float(np.median(stats['trace_tokens'])),
                  'censored_share': float(np.mean(stats['censored'])), 'ab_mass_median': float(np.median(stats['ab_mass'])),
                  'gen_tokens_per_second': stats['gen_tokens'] / max(stats['gen_seconds'], 1e-9),
                  'seconds_per_item': stats['gen_seconds'] / max(1, c0 + len(chunk)), 'load_seconds': load_s})
        progress(.05 + .94 * (c0 + len(chunk)) / max(1, len(todo)), m)
    if not records:
        raise RuntimeError('No complete matrices; no valid experiment result')
    if len(records) != len(items): raise RuntimeError('Incomplete eight-trace shard')
    metrics = summarize(records, len(items))
    metrics.update(PREDICTIONS)
    metrics['traces_per_pair_order'] = 8
    metrics['shard_trace_averaged_minus_single_prevalence'] = float(np.mean([flags(r['matrices']['logit_average'])['no_condorcet'] - r['baseline_flags']['no_condorcet'] for r in records]))
    def crossorder(recs):
        dis, spread, both, one = [], [], 0, 0
        from sim.n16.early_read import classify
        for r in recs:
            for p in r['pairs']:
                d1 = p['first']['logit_a'] - p['first']['logit_b']; d2 = p['reverse']['logit_a'] - p['reverse']['logit_b']
                dis.append(float((d1 > 0) == (d2 > 0))); spread.append(abs(d1 + d2) / 2)
            c1 = classify(r['matrices']['first'])['any_cycle']; c2 = classify(r['matrices']['reverse'])['any_cycle']
            both += int(c1 and c2); one += int(c1 != c2)
        return {'cross_order_sign_disagreement': float(np.mean(dis)), 'cross_order_logit_spread_mean': float(np.mean(spread)),
                'items_cycle_in_both_orders': both, 'items_cycle_in_one_order_only': one}
    metrics.update(crossorder(records))
    ts = stats['trace_tokens'] or [0]
    metrics.update({'cap_hit_share': float(np.mean(stats['cap_hit'])) if stats['cap_hit'] else None,
                    'trace_tokens_median': float(np.median(ts)), 'trace_tokens_mean': float(np.mean(ts)),
                    'censored_share': float(np.mean(stats['censored'])) if stats['censored'] else None,
                    'ab_mass_median': float(np.median(stats['ab_mass'])) if stats['ab_mass'] else None,
                    'ab_mass_min': float(np.min(stats['ab_mass'])) if stats['ab_mass'] else None,
                    'gen_tokens_per_second': stats['gen_tokens'] / max(stats['gen_seconds'], 1e-9),
                    'seconds_per_item_generation': stats['gen_seconds'] / max(1, len(todo)), 'load_seconds': load_s,
                    'share_no_condorcet_largest_judge': None, 'thinking_minus_nothinking_prevalence': None})
    import torch
    devices = torch.cuda.device_count()
    state = {'judge': a.judge, 'revision': rev, 'manifest_sha256': mhash, 'dataset': a.dataset, 'start': a.start, 'count': a.count,
             'mode': 'eight_trace_logit_mean', 'trace_conditional': False, 'trace_count': 8, 'sampling': SAMPLING, 'max_think': a.max_think, 'seed': a.seed,
             'readout': f'top-{TOPK} raw log-probs at the answer slot after </think>; vLLM bf16 logits',
             'exploitability_E0': float(np.mean([r['stats']['average']['exploitability_E0'] for r in records])),
             'regularized_gap_Etau': float(np.mean([r['stats']['average']['regularized_gap_Etau'] for r in records])),
             'cyclic_share_kappa': metrics.get('cyclic_share_kappa'), 'max_real_eigenvalue': None, 'oscillation_amplitude': None,
             'vllm': vllm.__version__, 'torch': torch.__version__, 'tp': a.tp, 'enforce_eager': a.eager, 'max_num_seqs': a.max_num_seqs, 'gdn_prefill_backend': gdn, 'max_model_len': max_len,
             'backend': 'cuda', 'dtype': 'bfloat16', 'analysis_version': 2, 'checkpoint_store': store,
             'gpus': [torch.cuda.get_device_name(i) for i in range(devices)], 'wall_seconds': time.time() - t0,
             'note': 'Eight-trace logit average: saved seed zero plus seeds 1..7. cap and throughput metrics cover new traces; per-pair cap_hits and trace_tokens cover all eight. Different estimand from a single conditional trace.'}
    res = {'metrics': metrics, 'state': state, 'cost': devices * (time.time() - t0) / 3600, 'tracking_url': None}
    (out / 'result.json').write_text(json.dumps(res, indent=2, default=str))
    progress(1, {k: v for k, v in metrics.items() if isinstance(v, (int, float))})
    print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
