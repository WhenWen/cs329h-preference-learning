"""Compact finished R5 judge artifacts into one frozen snapshot (file IO only, no computation).

Input: a directory of <run>/matrices.jsonl fetched from every done n16/n16d/n16e/n16f/n16g judge arm,
plus arms.json (run, node, judge, dataset, dtype, pool, commit, control, finished_at) from the ledger.
Output: sim/n16c/data/judge_logits.jsonl.gz, one line per (judge, dataset, item) with the raw A-vs-B
logit differences for both presentation orders, and sim/n16c/data/sources.json with provenance and
the duplicate choices.

Duplicate rule (same judge, dataset and item in several arms): prefer a CPU float32 arm (bf16 GPU
logits produce exact ties, see n16g), then a non-control arm, then the latest finished arm.
"""
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path


def odds(score):
    if score.get('logit_a') is not None and score.get('logit_b') is not None:
        return float(score['logit_a'] - score['logit_b'])
    p = min(max(float(score['p_a']), 1e-15), 1 - 1e-15)
    return math.log(p) - math.log1p(-p)


def main(src, dst):
    src = Path(src); dst = Path(dst)
    arms = {a['run']: a for a in json.loads((src / 'arms.json').read_text())}
    best = {}; dup = {}; missing = []; sources = []
    for run, arm in sorted(arms.items()):
        f = src / run / 'matrices.jsonl'
        if not f.exists() or f.stat().st_size == 0:
            missing.append(run); continue
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        sources.append(dict(run=run, sha256=sha, **{k: arm[k] for k in ('node', 'judge', 'dataset', 'dtype', 'pool', 'commit', 'control')}))
        rank = (arm['pool'] == 'cpu' and arm['dtype'] == 'float32', not arm['control'], arm.get('finished_at') or 0)
        for line in f.read_text().splitlines():
            if not line.strip(): continue
            r = json.loads(line)
            n = len(r['models'])
            pairs = sorted(r['pairs'], key=lambda p: (p['i'], p['j']))
            if len(pairs) != n * (n - 1) // 2: raise ValueError(f'{run} {r["id"]}: incomplete pairs')
            rec = dict(judge=arm['judge'], dataset=r['dataset'], id=r['id'], turn=r.get('turn'), models=r['models'],
                       run=run, node=arm['node'], pool=arm['pool'], dtype=arm['dtype'],
                       ij=[[p['i'], p['j']] for p in pairs],
                       d_first=[odds(p['first']) for p in pairs], d_reverse=[odds(p['reverse']) for p in pairs],
                       ab_mass_min=min(min(p['first'].get('ab_mass', 1.), p['reverse'].get('ab_mass', 1.)) for p in pairs))
            key = (arm['judge'], r['dataset'], r['id'])
            dup.setdefault(key, []).append(run)
            if key not in best or rank > best[key][0]:
                best[key] = (rank, rec)
    dst.mkdir(parents=True, exist_ok=True)
    with gzip.open(dst / 'judge_logits.jsonl.gz', 'wt') as g:
        for key in sorted(best):
            g.write(json.dumps(best[key][1]) + '\n')
    counts = {}
    for (judge, ds, _), (_, rec) in best.items():
        c = counts.setdefault(f'{judge}|{ds}', dict(items=0, cpu_fp32=0, other=0))
        c['items'] += 1; c['cpu_fp32' if rec['pool'] == 'cpu' and rec['dtype'] == 'float32' else 'other'] += 1
    (dst / 'sources.json').write_text(json.dumps(dict(
        snapshot_sha256=hashlib.sha256((dst / 'judge_logits.jsonl.gz').read_bytes()).hexdigest(),
        duplicate_rule='prefer cpu float32, then non-control, then latest finished',
        counts=counts, missing_runs=missing,
        duplicates={'|'.join(k): v for k, v in dup.items() if len(v) > 1}, sources=sources), indent=1))
    print(json.dumps(counts, indent=1)); print('missing', len(missing), 'records', len(best))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
