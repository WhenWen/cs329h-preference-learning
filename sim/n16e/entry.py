"""n16e entry: unchanged sim.n16.run judge on H100, plus a store probe and the 32B control.

With --n16e-control (Qwen2.5-32B bf16 on H100, MT items 0..7) it compares, item by item and
pair by pair, with the n16d float32 CPU result (r6577-r6584) and adds control_* metrics.
"""
import json, math, os, sys
from pathlib import Path
import numpy as np


def compare(records, ref):
    by_id = {r['id']: r for r in records}
    edge_abs, sign_agree, sign_n, kappa_diff, kappa_gpu, kappa_cpu, flips = [], [], 0, [], [], [], []
    p_abs = []
    for it in ref['items']:
        g = by_id.get(it['id'])
        if g is None:
            raise RuntimeError(f"control item {it['id']} missing from GPU run")
        gp = {(p['i'], p['j']): p for p in g['pairs']}
        for p in it['pairs']:
            q = gp[(p['i'], p['j'])]
            for order, key in (('first', 'first_logit_diff'), ('reverse', 'reverse_logit_diff')):
                dg = q[order]['logit_a'] - q[order]['logit_b']
                dc = p[key]
                edge_abs.append(abs(dg - dc))
                if abs(dc) > 0.05:  # sign compared only outside a small band around a tie
                    sign_n += 1
                    sign_agree.append(float((dg > 0) == (dc > 0)))
        P_g = np.array(g['matrices']['average']); P_c = np.array(it['matrix_average'])
        p_abs.append(float(np.max(np.abs(P_g - P_c))))
        kg = g['stats']['logit_average']['cyclic_share_kappa']; kc = it['stats']['logit_average']['cyclic_share_kappa']
        kappa_gpu.append(kg); kappa_cpu.append(kc); kappa_diff.append(abs(kg - kc))
        for view in ('average', 'logit_average'):
            for flag in ('no_condorcet', 'no_weak_condorcet', 'borda_outside_support'):
                flips.append(float(bool(g['stats'][view][flag]) != bool(it['stats'][view][flag])))
    return {
        'control_items': len(ref['items']),
        'control_kappa_gpu_mean': float(np.mean(kappa_gpu)),
        'control_kappa_cpu_mean': float(np.mean(kappa_cpu)),
        'control_kappa_max_abs_diff': float(np.max(kappa_diff)),
        'control_edge_logit_diff_median_abs': float(np.median(edge_abs)),
        'control_edge_logit_diff_max_abs': float(np.max(edge_abs)),
        'control_edge_sign_agreement': float(np.mean(sign_agree)) if sign_agree else None,
        'control_edge_sign_pairs': sign_n,
        'control_P_average_max_abs_diff': float(np.max(p_abs)),
        'control_flag_flip_rate': float(np.mean(flips)),
    }


def probe_store():
    """Check the durable checkpoint store before the long model download.

    No H100 arm has run this code before. If the store is unreachable, checkpoints go to a
    local directory: the run is still valid, it just cannot resume after a preemption.
    """
    import fsspec
    prefix = os.environ.get('LOOP_GCS_DIR')
    try:
        if not prefix:
            raise RuntimeError('LOOP_GCS_DIR unset')
        fs, path = fsspec.core.url_to_fs(prefix.rstrip('/') + '/keep/n16e/probe.json')
        with fs.open(path, 'w') as f:
            json.dump({'probe': True}, f)
        with fs.open(path, 'r') as f:
            json.load(f)
        print(f'n16e: checkpoint store ok ({prefix})', flush=True)
        return 'remote'
    except Exception as e:  # noqa: BLE001
        local = Path(os.environ.get('LOOP_RUN_DIR', '.')).parent / ('n16e-ckpt-' + os.environ.get('LOOP_RUN_ID', 'x'))
        local.mkdir(parents=True, exist_ok=True)
        os.environ['LOOP_GCS_DIR'] = 'file://' + str(local)
        print(f'n16e: checkpoint store unreachable ({type(e).__name__}); local checkpoints only, no resume after preemption', flush=True)
        return 'local'


def main():
    control = '--n16e-control' in sys.argv
    if control:
        sys.argv.remove('--n16e-control')
    out = Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)
    store = probe_store()
    from sim.n16 import run
    run.main()
    res = json.loads((out / 'result.json').read_text())
    res['state']['checkpoint_store'] = store
    import torch
    if torch.cuda.is_available():
        res['state']['gpus'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if control:
        ref = json.loads(Path('sim/n16e/ref_32b_cpu_fp32.json').read_text())
        records = [json.loads(x) for x in (out / 'matrices.jsonl').read_text().splitlines() if x.strip()]
        c = compare(records, ref)
        res['metrics'].update(c)
        res['state']['control_reference'] = 'n16d Qwen2.5-32B float32 CPU r6577-r6584 (commit 6eb5bdbb)'
        with (out / 'progress.jsonl').open('a') as h:
            h.write(json.dumps({'fraction': 1.0, 'metrics': c}) + '\n')
        ok = c['control_kappa_max_abs_diff'] <= 0.02 and (c['control_edge_sign_agreement'] or 0) >= 0.95
        print(json.dumps(c), '\nCONTROL', 'PASS' if ok else 'MISS', flush=True)
        # A miss is still a real measurement; the reader judges it against `expected`.
    (out / 'result.json').write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
