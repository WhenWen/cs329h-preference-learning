"""E6 / n29: circular-triad consistency coefficient zeta for every saved R5 judge.

Reads saved judge scores only (no inference):
  * n16c archive (committed at c1ae908d): Qwen2.5 1.5B-72B, Phi-3.5-mini, OLMo-2-7B, Inkling-2-Mini (thinking off),
    and the CPU-fp32 Qwen3.5 0.8B/2B/4B (precision sensitivity rows); MT-Bench and AlpacaEval.
  * n16g audit manifest (172 H100 arms on s3, as audited by r13440): Qwen3.5 ladder + Qwen3.8-27B, thinking on and off,
    MT-Bench; thinking on for 9B / 27B / Qwen3.8-27B on AlpacaEval.

Per prompt (one tournament over the 6 MT or 8 AlpacaEval answers) the views are:
  paper_r1, paper_r2   Pokharel et al. protocol: one presentation order per pair, chosen at random, hard verdict
  paper_mean           the same, averaged over 200 random order draws (the protocol's expectation)
  first, reverse       one fixed presentation order (answer i shown first / second)
  lavg                 logit-averaged P (our primary), strict majority, |P-1/2|<=1e-8 is a tie
  lavg_band            the same with our 1e-3 tie band
"""
import argparse, collections, concurrent.futures, csv, gzip, hashlib, json, math, os, time
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr

from sim.n29.zeta import (condorcet_winner, maximal_lottery, pair_seed, random_order_sign, random_tournament_zeta,
                          sign_from_margin, t_max, zeta)

D = Path('sim/n29/data')
LARGEST = 'Qwen/Qwen3.5-122B-A10B'
VIEWS = ['paper_r1', 'paper_r2', 'paper_mean', 'first', 'reverse', 'lavg', 'lavg_band']
PAPER_DRAWS = 200
BOOT = 2000
ARCHIVE_JUDGES = {'Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-3B-Instruct', 'Qwen/Qwen2.5-7B-Instruct',
                  'Qwen/Qwen2.5-14B-Instruct', 'Qwen/Qwen2.5-32B-Instruct', 'Qwen/Qwen2.5-72B-Instruct',
                  'microsoft/Phi-3.5-mini-instruct', 'allenai/OLMo-2-1124-7B-Instruct', 'thinkingmachines/Inkling-2-Mini'}
ARCHIVE_CPU_SENS = {'Qwen/Qwen3.5-0.8B', 'Qwen/Qwen3.5-2B', 'Qwen/Qwen3.5-4B'}
ORDER = ['Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-3B-Instruct', 'Qwen/Qwen2.5-7B-Instruct', 'Qwen/Qwen2.5-14B-Instruct',
         'Qwen/Qwen2.5-32B-Instruct', 'Qwen/Qwen2.5-72B-Instruct', 'microsoft/Phi-3.5-mini-instruct',
         'allenai/OLMo-2-1124-7B-Instruct', 'thinkingmachines/Inkling-2-Mini', 'Qwen/Qwen3.5-0.8B', 'Qwen/Qwen3.5-2B',
         'Qwen/Qwen3.5-4B', 'Qwen/Qwen3.5-9B', 'Qwen/Qwen3.5-27B', 'Qwen/Qwen3.5-35B-A3B', 'Qwen/Qwen3.5-122B-A10B',
         'Qwen/Qwen3.8-27B']


def odds(score):
    if 'logit_a' in score:
        return float(score['logit_a'] - score['logit_b'])
    p = min(max(score['p_a'], 1e-15), 1 - 1e-15)
    return float(math.log(p) - math.log1p(-p))


def fr_from_d(n, ij, d1s, d2s):
    F = np.zeros((n, n)); R = np.zeros((n, n))
    for (i, j), d1, d2 in zip(ij, d1s, d2s):
        F[i, j] = d1; F[j, i] = -d1   # first order: i shown as A
        R[i, j] = -d2; R[j, i] = d2   # reverse order: j shown as A
    return F, R


def load_archive(panel_ids):
    raw = (D / 'judge_logits_n16c.jsonl.gz').read_bytes()
    units = []
    for line in gzip.decompress(raw).splitlines():
        r = json.loads(line)
        j = r['judge']
        if j in ARCHIVE_JUDGES:
            mode = 'off'
        elif j in ARCHIVE_CPU_SENS and r['pool'] == 'cpu' and r['dtype'] == 'float32':
            mode = 'off_cpu_fp32'
        else:
            continue
        assert r['id'] in panel_ids[r['dataset']], (j, r['id'])
        assert r['models'] == panel_ids[r['dataset']][r['id']], (j, r['id'], 'models')
        F, R = fr_from_d(len(r['models']), r['ij'], r['d_first'], r['d_reverse'])
        units.append(dict(judge=j, mode=mode, dataset=r['dataset'], id=r['id'], F=F, R=R, source=r['run'],
                          precision=f"{r['pool']}-{r['dtype']}", origin='n16c-archive'))
    return units, dict(file='judge_logits_n16c.jsonl.gz', sha256=hashlib.sha256(raw).hexdigest(), records=len(units))


def fetch(src):
    import fsspec
    base = src['store'].rstrip('/')
    last = None
    for suffix in ['/keep/run/matrices.jsonl', '/matrices.jsonl']:
        for attempt in range(4):
            try:
                with fsspec.open(base + suffix, 'rb') as f:
                    raw = f.read()
                return src, [json.loads(l) for l in raw.splitlines() if l.strip()], dict(
                    run=src['run'], uri=base + suffix, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
            except FileNotFoundError as e:
                last = e
                break
            except Exception as e:  # transient store errors: retry, then fail loudly
                last = e
                time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"cannot read {base}: {last!r}")


def load_manifest(panel_ids, only_judge=None, progress=None):
    man = json.loads((D / 'n16g_audit_manifest.json').read_text())['sources']
    if only_judge:
        man = [s for s in man if s['judge'] == only_judge]
    units, receipts, seen = [], [], set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for k, (src, recs, receipt) in enumerate(pool.map(fetch, man)):
            mode = src['mode']; ds = src['dataset']; j = src['judge']
            st = src['result']['state']
            assert st['judge'] == j and st['dataset'] == ds and (st.get('mode') == 'thinking_on') == (mode == 'on'), src['run']
            assert len(recs) == src['count'], (src['run'], len(recs), src['count'])
            for r in recs:
                key = (j, mode, ds, r['id'])
                assert key not in seen, key
                seen.add(key)
                assert r['models'] == panel_ids[ds][r['id']], (src['run'], r['id'])
                n = len(r['models'])
                ij = [(p['i'], p['j']) for p in r['pairs']]
                F, R = fr_from_d(n, ij, [odds(p['first']) for p in r['pairs']], [odds(p['reverse']) for p in r['pairs']])
                Psaved = np.asarray(r['matrices']['logit_average'], dtype=float)
                assert np.max(np.abs(expit((F + R) / 2) - Psaved)) < 1e-9, (src['run'], r['id'], 'reconstruction')
                units.append(dict(judge=j, mode=mode, dataset=ds, id=r['id'], F=F, R=R, source=src['run'],
                                  precision='h100-bf16', origin='n16g-manifest',
                                  cap_hits=sum(bool(p[o].get('cap_hit')) for p in r['pairs'] for o in ('first', 'reverse'))))
            receipts.append(receipt)
            if progress:
                progress(0.05 + 0.5 * (k + 1) / len(man), source_arms=k + 1)
    return units, receipts


def analyze_unit(u):
    F, R = u['F'], u['R']; n = len(F)
    L = (F + R) / 2; P = expit(L)
    out = dict(judge=u['judge'], mode=u['mode'], dataset=u['dataset'], id=u['id'], n=n, t_max=t_max(n),
               source=u['source'], precision=u['precision'], origin=u['origin'])
    signs = {'first': sign_from_margin(F, 0.0), 'reverse': sign_from_margin(R, 0.0),
             'lavg': sign_from_margin(P - .5, 1e-8), 'lavg_band': sign_from_margin(P - .5, 1e-3)}
    for run in (1, 2):
        rng = np.random.default_rng(pair_seed('n29', u['judge'], u['mode'], u['dataset'], u['id'], run))
        signs[f'paper_r{run}'] = random_order_sign(F, R, rng)
    for v, S in signs.items():
        z = zeta(S)
        out[f'zeta_{v}'] = z['zeta']; out[f'zeta_{v}_ties_break'] = z['zeta_ties_break_cycles']
        out[f'triads_{v}'] = z['triads_expected']; out[f'ties_{v}'] = z['ties']
    rng = np.random.default_rng(pair_seed('n29', u['judge'], u['mode'], u['dataset'], u['id'], 'mean'))
    out['zeta_paper_mean'] = float(np.mean([zeta(random_order_sign(F, R, rng))['zeta'] for _ in range(PAPER_DRAWS)]))
    # theory-side quantities on the primary matrix
    b = L.mean(1); den = float(np.sum(L * L))
    out['kappa'] = float(np.sum((L - b[:, None] + b[None, :]) ** 2) / den) if den > 1e-24 else 0.0
    S = signs['lavg']
    cw = condorcet_winner(S)
    Pm = P.copy(); np.fill_diagonal(Pm, np.nan)
    borda = np.nanmean(Pm, axis=1)
    bw = int(np.argmax(borda))
    x = maximal_lottery(P)
    supp = set(np.flatnonzero(x > 1e-6).tolist())
    out.update(condorcet_exists=int(cw is not None), borda_winner=bw, condorcet_winner=-1 if cw is None else cw,
               ml_support_size=len(supp), borda_outside_ml_support=int(bw not in supp),
               borda_ne_condorcet=int(cw is not None and bw != cw),
               zeta1_borda_ne_condorcet=int(out['zeta_lavg'] == 1.0 and cw is not None and bw != cw),
               cycle_but_condorcet=int(out['zeta_lavg'] < 1.0 and cw is not None),
               any_circular_triad=int(out['zeta_lavg'] < 1.0),
               paper_r1_r2_disagree_edges=int(np.sum(np.triu(signs['paper_r1'] != signs['paper_r2'], 1))),
               position_offset=float(np.mean([(F[i, j] - R[i, j]) / 2 for i in range(n) for j in range(i + 1, n)])),
               cap_hits=u.get('cap_hits'))
    return out


def boot_ci(values, rng):
    v = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(v), size=(BOOT, len(v)))
    m = v[idx].mean(1)
    return float(np.quantile(m, .025)), float(np.quantile(m, .975))


def summarize(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r['judge'], r['mode'], r['dataset'])].append(r)
    out = []
    for (j, mode, ds), rr in groups.items():
        rng = np.random.default_rng(pair_seed('n29-boot', j, mode, ds))
        n = rr[0]['n']
        g = dict(judge=j, mode=mode, dataset=ds, prompts=len(rr), n_answers=n, t_max=t_max(n),
                 zeta_random_tournament=random_tournament_zeta(n), precision=rr[0]['precision'],
                 sources=len({r['source'] for r in rr}))
        for v in VIEWS:
            vals = [r[f'zeta_{v}'] for r in rr]
            g[f'zeta_{v}'] = float(np.mean(vals))
            g[f'zeta_{v}_lo'], g[f'zeta_{v}_hi'] = boot_ci(vals, rng)
            if v != 'paper_mean':
                g[f'zeta_{v}_ties_break'] = float(np.mean([r[f'zeta_{v}_ties_break'] for r in rr]))
                g[f'ties_{v}'] = int(sum(r[f'ties_{v}'] for r in rr))
        g['zeta_paper_bar'] = (g['zeta_paper_r1'] + g['zeta_paper_r2']) / 2
        for k in ('any_circular_triad', 'condorcet_exists', 'borda_outside_ml_support', 'borda_ne_condorcet',
                  'zeta1_borda_ne_condorcet', 'cycle_but_condorcet'):
            g[f'share_{k}'] = float(np.mean([r[k] for r in rr]))
            g[f'share_{k}_lo'], g[f'share_{k}_hi'] = boot_ci([r[k] for r in rr], rng)
        g['kappa_mean'] = float(np.mean([r['kappa'] for r in rr]))
        rho = spearmanr([1 - r['zeta_lavg'] for r in rr], [r['kappa'] for r in rr])[0]
        g['spearman_circularity_kappa'] = None if rho is None or not np.isfinite(rho) else float(rho)
        # derived, model-based: circular triads as a fraction of a random tournament's, comparable across n
        g['circularity_vs_random_lavg'] = (1 - g['zeta_lavg']) / (1 - g['zeta_random_tournament'])
        g['circularity_vs_random_paper_bar'] = (1 - g['zeta_paper_bar']) / (1 - g['zeta_random_tournament'])
        g['paper_r1_r2_edge_disagreement'] = float(np.mean([r['paper_r1_r2_disagree_edges'] for r in rr]) / (n * (n - 1) / 2))
        caps = [r['cap_hits'] for r in rr if r['cap_hits'] is not None]
        g['cap_hit_share'] = float(sum(caps) / (len(caps) * n * (n - 1))) if caps and mode == 'on' else None
        out.append(g)
    key = lambda g: (g['dataset'] != 'mt', ORDER.index(g['judge']) if g['judge'] in ORDER else 99, g['mode'])
    return sorted(out, key=key)


def paper_rows():
    p = json.loads((D / 'pokharel_tables.json').read_text())
    rows = []
    for ds, tab in p['tables'].items():
        for model, v in tab.items():
            z = v['zeta_bar']
            rows.append(dict(model=model, dataset=ds, n_items=p['m'], zeta_1=v['zeta_1'], zeta_2=v['zeta_2'], zeta_bar=z,
                             tau_cons=v['tau_cons'], zeta_random_tournament=random_tournament_zeta(p['m']),
                             circularity_vs_random=(1 - z) / (1 - random_tournament_zeta(p['m']))))
    return rows, p


def figure(groups, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = {'off': '#257de0', 'on': '#f47230', 'off_cpu_fp32': '#6a4ce2'}
    markers = {'off': 'o', 'on': 's', 'off_cpu_fp32': 'D'}
    labels = {'off': 'thinking off (H100 / archive)', 'on': 'thinking on (trace-conditional)', 'off_cpu_fp32': 'thinking off, CPU fp32'}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={'width_ratios': [17, 9]}, sharey=True)
    for ax, ds, title in [(axes[0], 'mt', 'MT-Bench (6 answers, T_max = 8)'), (axes[1], 'alpaca', 'AlpacaEval (8 answers, T_max = 20)')]:
        gg = [g for g in groups if g['dataset'] == ds]
        judges = [j for j in ORDER if any(g['judge'] == j for g in gg)]
        xs = {j: k for k, j in enumerate(judges)}
        for mode, dx in [('off', -.18), ('off_cpu_fp32', 0), ('on', .18)]:
            pts = [g for g in gg if g['mode'] == mode]
            if not pts:
                continue
            x = [xs[g['judge']] + dx for g in pts]
            y = [g['zeta_lavg'] for g in pts]
            err = [[g['zeta_lavg'] - g['zeta_lavg_lo'] for g in pts], [g['zeta_lavg_hi'] - g['zeta_lavg'] for g in pts]]
            ax.errorbar(x, y, yerr=err, fmt=markers[mode], ms=6, color=colors[mode], lw=1.2, capsize=0, label=labels[mode])
            ax.plot(x, [g['zeta_paper_mean'] for g in pts], '_', ms=9, mew=1.6, color=colors[mode], alpha=.6)
        ax.set_xticks(range(len(judges)), [j.split('/')[-1].replace('-Instruct', '') for j in judges], rotation=40, ha='right')
        ax.set_title(title)
        ax.grid(axis='y', color='#dddddd', lw=.6)
    axes[0].set_ylabel('mean ζ over prompts (95% bootstrap CI)')
    from matplotlib.lines import Line2D
    handles, labs = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color='#777777', marker='_', ms=9, mew=1.6, ls='none'))
    labs.append('Pokharel et al. protocol (same colour)')
    axes[1].legend(handles, labs, frameon=False, loc='lower right', fontsize=7.5)
    fig.text(.01, .01, 'Markers: logit-averaged P, strict majority. Dashes: Pokharel et al. protocol (random presentation order per pair).', fontsize=7.5)
    fig.tight_layout(rect=(0, .04, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'n29-zeta-by-judge.{ext}', dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only-judge', default=None, help='control: read only this judge from the s3 manifest')
    a = ap.parse_args()
    out = Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)

    def progress(f, **m):
        with (out / 'progress.jsonl').open('a') as h:
            h.write(json.dumps({'fraction': f, 'metrics': m}) + '\n')

    import unittest
    from sim.n29.test_zeta import ZetaTests
    res = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(ZetaTests))
    if not res.wasSuccessful():
        raise SystemExit('zeta unit controls failed')
    progress(.01, unit_controls_pass=1)

    panel = json.loads((D / 'panel.json').read_text())
    panel_ids = collections.defaultdict(dict)
    for x in panel['items']:
        panel_ids[x['dataset']][x['id']] = x['models']
    units, receipts = load_manifest(panel_ids, a.only_judge, progress)
    if not a.only_judge:
        au, arec = load_archive(panel_ids)
        units += au; receipts.append(arec)
    progress(.6, units=len(units))
    with concurrent.futures.ProcessPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        rows = list(pool.map(analyze_unit, units, chunksize=32))
    progress(.85, units=len(rows))
    groups = summarize(rows)

    def grp(j, mode, ds='mt'):
        return next((g for g in groups if (g['judge'], g['mode'], g['dataset']) == (j, mode, ds)), None)

    big = grp(LARGEST, 'on')
    if big is None or big['prompts'] != 160:
        raise SystemExit(f'largest judge thinking-on MT incomplete: {big and big["prompts"]}')
    # completeness: every (judge, mode, dataset) group from the manifest must hold the full panel
    for g in groups:
        if g['precision'] == 'h100-bf16':
            full = len(panel_ids[g['dataset']])
            if g['prompts'] != full:
                raise SystemExit(f"incomplete group {g['judge']} {g['mode']} {g['dataset']}: {g['prompts']}/{full}")
    big_off = grp(LARGEST, 'off')
    tag = os.environ.get('LOOP_RUN_ID', 'local')
    with (out / f'n29-zeta-per-prompt-{tag}.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (out / f'n29-zeta-by-judge-{tag}.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(groups[0])); w.writeheader(); w.writerows(groups)
    (out / f'n29-zeta-by-judge-{tag}.json').write_text(json.dumps(groups, indent=1))
    (out / f'n29-source-receipts-{tag}.json').write_text(json.dumps(receipts, indent=1))

    metrics = dict(zeta_largest_judge=big['zeta_lavg'], zeta_largest_judge_lo=big['zeta_lavg_lo'], zeta_largest_judge_hi=big['zeta_lavg_hi'],
                   zeta_largest_judge_paper_protocol=big['zeta_paper_mean'],
                   zeta_largest_judge_off=None if big_off is None else big_off['zeta_lavg'],
                   share_no_condorcet_largest_judge=1 - big['share_condorcet_exists'],
                   share_any_circular_triad_largest_judge=big['share_any_circular_triad'],
                   groups=len(groups), prompt_tournaments=len(rows), unit_controls_pass=1)
    if not a.only_judge:
        prow, p = paper_rows()
        with (out / f'n29-pokharel-comparison-{tag}.csv').open('w') as f:
            w = csv.DictWriter(f, fieldnames=list(prow[0])); w.writeheader(); w.writerows(prow)
        q7 = grp('Qwen/Qwen2.5-7B-Instruct', 'off')
        metrics.update(zeta_qwen25_7b_mt_paper_protocol=q7['zeta_paper_bar'], zeta_qwen25_7b_mt_lavg=q7['zeta_lavg'],
                       circularity_vs_random_qwen25_7b_mt=q7['circularity_vs_random_paper_bar'],
                       circularity_vs_random_qwen25_7b_pokharel_mean=float(np.mean([r['circularity_vs_random'] for r in prow if 'Qwen' in r['model']])),
                       zeta_min_judge_mt=min(g['zeta_lavg'] for g in groups if g['dataset'] == 'mt'),
                       share_zeta1_borda_ne_condorcet_all=float(np.mean([r['zeta1_borda_ne_condorcet'] for r in rows])),
                       share_cycle_but_condorcet_all=float(np.mean([r['cycle_but_condorcet'] for r in rows])))
        for g in groups:
            metrics[f"zeta|{g['judge'].split('/')[-1]}|{g['mode']}|{g['dataset']}"] = g['zeta_lavg']
        figure(groups, out)
    state = dict(cyclic_share_kappa=big['kappa_mean'], exploitability_E0=None, regularized_gap_Etau=None,
                 max_real_eigenvalue=None, oscillation_amplitude=None,
                 note='zeta read from saved judge scores; no dynamics run here, so E0/E_tau/eigenvalue/oscillation are not measured',
                 largest_judge=LARGEST, primary_view='logit-averaged P, strict majority, ties |P-1/2|<=1e-8 broken by fair coin (expected count)',
                 rewardbench2='not included: n27 has not landed')
    (out / 'result.json').write_text(json.dumps({'metrics': metrics, 'state': state, 'cost': 0.05, 'tracking_url': ''}, indent=1))
    progress(1, **{k: v for k, v in metrics.items() if '|' not in k})
    print(json.dumps({k: v for k, v in metrics.items() if '|' not in k}, indent=1))
    for g in groups:
        print(f"{g['dataset']:6s} {g['judge']:36s} {g['mode']:13s} n={g['prompts']:3d} zeta_lavg={g['zeta_lavg']:.4f} "
              f"[{g['zeta_lavg_lo']:.4f},{g['zeta_lavg_hi']:.4f}] band={g['zeta_lavg_band']:.4f} paper={g['zeta_paper_mean']:.4f} "
              f"r1={g['zeta_paper_r1']:.4f} r2={g['zeta_paper_r2']:.4f} first={g['zeta_first']:.4f} rev={g['zeta_reverse']:.4f} "
              f"anycyc={g['share_any_circular_triad']:.3f} noCW={1 - g['share_condorcet_exists']:.3f} kappa={g['kappa_mean']:.3f}")


if __name__ == '__main__':
    main()
