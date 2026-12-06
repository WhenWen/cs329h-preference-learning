"""Publish an n93 CPU pass into shared/ (file I/O and string edits only).

  rloop fetch RUN 'keep/run/*' 'result.json' 'progress.jsonl' --to DIR
  python3 sim/assembly/publish93.py --shared SHARED --run RUN --fetched DIR

DIR may hold keep/run/{figures,results} or figures/ and results/ at its root (rloop fetch layouts differ).
Updates per block: the **Status:** line (final/partial with arm counts and open extensions), a
'**What the evidence says:**' paragraph, the figure link; inserts the n93 tables between n93 markers after the intro.
Creates results/READY only when all 16 blocks and required follow-ups are final.
"""
import argparse, json, pathlib, re, shutil, fcntl, os

ROOT = pathlib.Path(__file__).resolve().parent


RETRACTED = re.compile(r'\*\*RETRACTED numerical warning \(j0458[^\n]*\n')
REMOVED = ('**Removed (n96):** a progress count from one invalid n17b recovery arm stood here. The recovery manifest '
           'carried a corrupted temperature (infrastructure audit j0461), so the count is not evidence and is no longer quoted.\n')


def scrub_invalid(text):
    return RETRACTED.sub(lambda m: REMOVED, text)


def find(base, name):
    hits = sorted(base.rglob(name))
    return hits[0] if hits else None


CLI = ['/scr/kaiyue/iris-gateway-venv/bin/python', '-m', 'research_loop.cli']


def realdata_figures(resdir, fetched, shared):
    """n97: copy the figures of each real-data final-read (n20-n29) into shared/figures, once per run; never fails the pass."""
    import subprocess
    f = resdir / 'n97-real-data.json'
    if not f.exists():
        return []
    links = []
    for row in json.loads(f.read_text())['rows']:
        run = row.get('final_read')
        if row['node'] == 'n27' and (resdir / 'n100-delivery-sources').exists():
            continue  # q0090: old unequal-coverage accuracy plots are not comparative evidence
        if not run or (row['node'] == 'n23' and (resdir / 'n99-assembly.md').exists()):
            continue
        cache = fetched.parent.parent / 'realdata' / run
        if not (cache / '.done').exists():
            try:
                subprocess.run(CLI + ['fetch', run, 'keep/run/*.png', 'keep/run/*.pdf', 'keep/run/*/*.png', 'keep/run/*/*.pdf', '--to', str(cache)],
                               timeout=300, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                cache.mkdir(parents=True, exist_ok=True); (cache / '.done').write_text('')
            except Exception as e:
                print('n97 real-data figure fetch failed for', run, repr(e)); continue
        for g in sorted(cache.rglob('*.png')):
            name = f"n97-{row['node']}-{g.name}"
            shutil.copyfile(g, shared / 'figures' / name)
            pdf = g.with_suffix('.pdf')
            if pdf.exists(): shutil.copyfile(pdf, shared / 'figures' / (name[:-4] + '.pdf'))
            pooled = ' (pooled real-data dynamics figure)' if row['node'] == 'n23' else ''
            links.append(f"- {row['node']} ({run}){pooled}: [{g.name}](../figures/{name})")
    return links


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--shared', type=pathlib.Path, required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--fetched', type=pathlib.Path, required=True)
    a = p.parse_args()
    lock = (a.shared / 'results/.n93-publish.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    md = find(a.fetched, 'n93-assembly.md'); assert md, 'n93-assembly.md missing from fetched outputs'
    resdir = md.parent; figdir = resdir.parent / 'figures'
    result = json.loads(find(a.fetched, 'result.json').read_text())
    status = json.loads((resdir / 'n93-block-status.json').read_text())
    latest = a.shared / 'results/rolling/n93-latest.json'
    if latest.exists():
        previous = json.loads(latest.read_text())
        if previous['snapshot_utc'] > result['snapshot_utc']:
            print(json.dumps({'run':a.run,'skipped':'newer snapshot already published'})); return
    assert result['metrics']['sections_present'] == 16
    assert len(list(figdir.glob('*.png'))) >= 16
    dest = a.shared / 'results/rolling' / a.run; dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(resdir, dest, dirs_exist_ok=True)
    def archive_links(match):
        label, url = match.groups()
        if re.match(r'^[a-z]+:|^/|^#', url): return match.group(0)
        target = (a.shared / 'results/sections' / url).resolve()
        if not target.exists():
            alternate = (a.shared / 'results' / url).resolve()
            if alternate.exists(): target = alternate
        return f'[{label}]({os.path.relpath(target, dest / "owner_sections")})'

    for note in (dest / 'owner_sections').glob('*.md'):
        # Most owner sections live under results/sections. Their original links are preserved as provenance;
        # link readers to the live original too, whose relative paths retain the intended base.
        note.write_text(f'[Live owner section](../../../sections/{note.name})\n\n' + re.sub(r'\[([^\]]+)\]\(([^)]+)\)', archive_links, scrub_invalid(note.read_text())))
    shutil.copyfile(find(a.fetched, 'result.json'), dest / 'result.json')
    for f in figdir.glob('*'):
        assert f.stat().st_size > 1000; shutil.copyfile(f, a.shared / 'figures' / f.name)
    spec = {b['id']: b for b in json.loads((resdir / 'blocks93.json').read_text())['blocks']}
    summary = a.shared / 'results/SUMMARY.md'; original_text = summary.read_text(); text = original_text
    final_n = sum(s['final'] for s in status)
    gate = json.loads((resdir / 'n93-readiness.json').read_text())
    assert len(status) == 16
    # New R8 section is mandatory, even if production is pending.
    if '<!-- rolling:R8:start -->' not in text:
        text += '\n<!-- rolling:R8:start -->\n## R8 — dense per-prompt human votes\n\n' + spec['R8']['says'] + '\n<!-- rolling:R8:end -->\n'
    for s in status:
        key = s['block']; begin = f'<!-- rolling:{key}:start -->'; end = f'<!-- rolling:{key}:end -->'
        assert begin in text, f'missing section {key}'
        left, rest = text.split(begin, 1); section, right = rest.split(end, 1)
        counts = ', '.join(f'{k}: {v}' for k, v in (s['counts'] or {}).items())
        core = ', '.join(f'{k} {v}' for k, v in s['core'].items())
        open_ext = ', '.join(s['open_extensions']) or 'none'
        held = f" Held open: {s['hold']}." if s.get('hold') else ''
        if s.get('limitation'): held += f" Limitation: {s['limitation']}"
        line = (f"**Status:** {'FINAL' if s['final'] else 'PARTIAL'}{held} (n93 pass {a.run}, snapshot {result.get('snapshot_utc')}, ledger through "
                f"{result.get('ledger_last_id')}). Core nodes: {core}. Extensions still open: {open_ext}. Ledger arms in scope: "
                f"{s['arms_done']} done of {s['arms_total']} submitted ({counts}).")
        if re.search(r'\*\*Status:\*\*', section):
            section = re.sub(r'\*\*Status:\*\*[^\n]*', lambda m: line, section, count=1)
        else:  # owner-rewritten section without a Status line: insert one under the heading
            hl = re.search(r'^## [^\n]*\n', section, re.M)
            section = section[:hl.end()] + '\n' + line + '\n' + section[hl.end():] if hl else '\n' + line + '\n' + section
        says = f"**What the evidence says:** {spec[key]['says']}"
        if '**What the evidence says:**' in section:
            section = re.sub(r'\*\*What the evidence says:\*\*[^\n]*', lambda m: says, section, count=1)
        else:
            section = section.replace(line + '\n', line + '\n\n' + says + '\n', 1)
        if key == '6':
            section = re.sub(r'\*\*Prereg verdict:\*\*[^\n]*', '**Prereg verdict:** T5(a) and the tested continuous/decreasing-step convergence predictions held in the completed n06 grid. Constant-step failures remain. Unrestricted global DPO convergence remains pending in n06b.', section, count=1)
        fig = (f"**n93 figure:** [rolling panel](../figures/rolling-{key}.png) ([PDF](../figures/rolling-{key}.pdf)), "
               f"re-rendered by {a.run}; [arm table](rolling/{a.run}/block-{key}-arms.json).")
        if '**n93 figure:**' in section:
            section = re.sub(r'\*\*n93 figure:\*\*[^\n]*', lambda m: fig, section, count=1)
        else:
            section = section.rstrip('\n') + f'\n\n{fig}\n'
        section = re.sub(r'\*\*n92 figure:\*\*[^\n]*\n?', '', section)
        # Keep existing owner prose; replace only this assembler's clearly marked latest update.
        owner_map = {'1':['block1_n01e_early_j0234.md','n13b.md'], '6':['n15b-early-j0244.md'],
                     'R5':['n16.md','n16b.md','n16d.md','n16e.md','n16f.md','n16g.md'], 'R6':['n17b.md'], 'R7':['n18b.md'], 'R8':['n19.md','n19b.md'], '9':['n09d.md']}
        notes = []
        for name in owner_map.get(key, []):
            src = resdir / 'owner_sections' / name
            if src.exists():
                notes.append(f'- [Current owner evidence: {name}](rolling/{a.run}/owner_sections/{name})')
        node_data = json.loads((resdir / 'node_status.json').read_text())
        reviews = []
        for node in list(s['core']) + list(s['extensions']):
            v = node_data.get(node, {})
            if node == 'n15' and v.get('summary'):
                reviews.append('**Historical n15 comparison:** superseded for cross-family speed recommendations by n15b/r6093 after correcting oracle counts and target definitions; the original outcome remains in node_status.json.')
                continue
            if v.get('summary'):
                reviews.append(f'**{node} owner outcome ({v.get("status")}):** ' + v['summary'])
        # Full reviews are data copied under shared/results, and explicitly attributed.
        update = f'<!-- n93-update:{key}:start -->\n### Latest assembly evidence ({a.run})\n\n' + '\n'.join(notes)
        if reviews: update += '\n\n' + '\n\n'.join(reviews)
        if key == 'R5':
            update += '\n\nPrecision qualification remains pending: judge-size prevalence must use the matched MT-only panel and report fp32/bf16 winner/cycle flips. The current n16d launch uses float32; that fact alone does not supply the requested paired precision check. Original n16b counts stay unchanged by mismatch probes.\n'
        unit_audit=resdir/'n93-scoring-unit-audit.json'
        if unit_audit.exists():
            corrections=[r for r in json.loads(unit_audit.read_text()) if r['node'] in list(s['core'])+list(s['extensions']) and (r['changed_verdict'] or r['correction_needed'])]
            if corrections:
                update+='\n\n**Current scoring-unit correction (supersedes older owner score statements):** '+ '; '.join(
                    f"{r['id']}: {r['transition']}, measured {r['measured']}, unit {r['unit']}" for r in corrections)+'.\n'
        update += f'\n<!-- n93-update:{key}:end -->\n'
        pattern = rf'<!-- n93-update:{re.escape(key)}:start -->.*?<!-- n93-update:{re.escape(key)}:end -->\n?'
        section = re.sub(pattern, '', section, flags=re.S)
        section = section.rstrip() + '\n\n' + update
        text = left + begin + section + end + right
    frag = (f"<!-- n93:start -->\n## Campaign overview (n93 pre-report pass, {a.run})\n\n"
            f"**{final_n} of 16 blocks final.** " +
            ('All 16 sections are final for delivery, with the named gaps below; READY created.' if gate['ready'] and gate.get('delivery_authorization') else 'Every block and required follow-up is final; READY created.' if gate['ready'] else
             'Still partial: ' + ', '.join(s['block'] for s in status if not s['final']) + '. READY is absent.') +
            f" Figure: [campaign agreement by node](../figures/n93-campaign-agreement.png) ([PDF](../figures/n93-campaign-agreement.pdf)).\n\n"
            + md.read_text() + "<!-- n93:end -->\n")
    text = re.sub(r'<!-- n92:start -->.*?<!-- n92:end -->\n?', '', text, flags=re.S)
    if '<!-- n93:start -->' in text:
        text = re.sub(r'<!-- n93:start -->.*?<!-- n93:end -->\n', lambda m: frag, text, count=1, flags=re.S)
    else:
        i = text.index('\n<!-- rolling:1:start -->'); text = text[:i] + '\n' + frag + text[i:]
    # Replace stale top-level completion statements while retaining the full old summary as provenance.
    old_intro, tail = text.split('<!-- n93:start -->', 1)
    (dest / 'SUMMARY-before.md').write_text(original_text)
    text = ('# Rolling experimental results\n\n'
            f'Current assembly: {a.run}; snapshot {result.get("snapshot_utc")}; ledger through {result.get("ledger_last_id")}. '
            'Measured results and derived bookkeeping are separate from conjectures. Each owner review retains its own cutoff; '
            'an unfinished experiment is pending, never counted as a successful result. Historical detail below may have earlier cutoffs; latest assembly evidence and linked owner reviews take precedence.\n\n'
            f'[Preserved previous summary](rolling/{a.run}/SUMMARY-before.md). '
            f'[Prediction table](rolling/{a.run}/n93-predictions.json). '
            f'[Denominator audit](rolling/{a.run}/n93-campaign-agreement.json).\n\n'
            '<!-- n93:start -->' + tail)
    # n96: its additions sit right after the n93 overview; links point into this run's archive.
    text = re.sub(r'<!-- n96:start -->.*?<!-- n96:end -->\n?', '', text, flags=re.S)
    n96 = resdir / 'n96-assembly.md'
    if n96.exists():
        body = n96.read_text().replace('](n96-', f'](rolling/{a.run}/n96-')
        if (figdir / 'n96-avgfloor-j0460.png').exists():
            body += ('\nFigure: [averaging plus floor](../figures/n96-avgfloor-j0460.png) '
                     '([PDF](../figures/n96-avgfloor-j0460.pdf)).\n')
        text = text.replace('<!-- n93:end -->\n', '<!-- n93:end -->\n\n<!-- n96:start -->\n' + body + '<!-- n96:end -->\n', 1)
    # n97: its additions follow the n96 block; links point into this run's archive.
    text = re.sub(r'<!-- n97:start -->.*?<!-- n97:end -->\n?', '', text, flags=re.S)
    n97 = resdir / 'n97-assembly.md'
    if n97.exists():
        body = n97.read_text().replace('](n97-', f'](rolling/{a.run}/n97-')
        if (figdir / 'n97-floor-frontier.png').exists():
            body += ('\nFigure: [sampling-floor frontier, stabilized versus recovered](../figures/n97-floor-frontier.png) '
                     '([PDF](../figures/n97-floor-frontier.pdf)).\n')
        figs = realdata_figures(resdir, a.fetched, a.shared)
        if figs:
            body += '\nReal-data final-read figures:\n' + '\n'.join(figs) + '\n'
        anchor = '<!-- n96:end -->\n' if '<!-- n96:end -->\n' in text else '<!-- n93:end -->\n'
        text = text.replace(anchor, anchor + '\n<!-- n97:start -->\n' + body + '<!-- n97:end -->\n', 1)
    # n99 uses the same publication lock and archived sources as earlier passes.
    text = re.sub(r'<!-- n99:start -->.*?<!-- n99:end -->\n?', '', text, flags=re.S)
    n99 = resdir / 'n99-assembly.md'
    if n99.exists():
        body = n99.read_text().replace('](n99-', f'](rolling/{a.run}/n99-')
        anchor = '<!-- n97:end -->\n'
        text = text.replace(anchor, anchor + '\n<!-- n99:start -->\n' + body + '<!-- n99:end -->\n', 1)
    # N100 closing status is published under the same lock, before READY.
    text = re.sub(r'<!-- n100:start -->.*?<!-- n100:end -->\n?', '', text, flags=re.S)
    n100 = resdir / 'n100-assembly.md'
    if n100.exists():
        closing = json.loads((resdir / 'n100-closing-status.json').read_text())
        assert gate['ready'] == closing['ready']
        assert not gate['ready'] or all(r['final'] for r in closing['closing_nodes'])
        body = n100.read_text().replace('](n100-', f'](rolling/{a.run}/n100-').replace('](n99-', f'](rolling/{a.run}/n99-')
        anchor = '<!-- n99:end -->\n'
        assert anchor in text
        text = text.replace(anchor, anchor + '\n<!-- n100:start -->\n' + body + '<!-- n100:end -->\n', 1)
    if n100.exists() and (a.shared / 'results/READY').exists() and latest.exists():
        previous = json.loads(latest.read_text())['run']
        old_pred = a.shared / 'results/rolling' / previous / 'n93-predictions.json'
        changes = []
        if old_pred.exists():
            old_rows = {r['id']: r for r in json.loads(old_pred.read_text())['node_predictions']}
            for row in json.loads((resdir / 'n93-predictions.json').read_text())['node_predictions']:
                old = old_rows.get(row['id'])
                if old and (old['verdict'], old.get('measured')) != (row['verdict'], row.get('measured')):
                    changes.append({'id': row['id'], 'before': old, 'after': row})
        (dest / 'n100-after-delivery-changes.json').write_text(json.dumps(changes, indent=2))
        note = ('\n### After the 06:30 delivery: update ' + a.run + '\n\n'
                + ('Changed readings/verdicts: ' + '; '.join(r['id'] + ': ' + r['before']['verdict'] + ' -> ' + r['after']['verdict'] for r in changes) if changes else 'No prediction reading or verdict changed in this pass.')
                + f' [Before/after evidence](rolling/{a.run}/n100-after-delivery-changes.json).\n')
        text = text.replace('<!-- n100:end -->', note + '<!-- n100:end -->', 1)
    # n96: numbers from the invalid n17b recovery arms (j0461) are removed, not merely labelled retracted.
    text = scrub_invalid(text)
    live = a.shared / 'results/sections/n17b-early-j0446.md'
    if live.exists() and scrub_invalid(live.read_text()) != live.read_text():
        live.write_text(scrub_invalid(live.read_text()))
    if any(s['block'] == '7' and s['final'] for s in status):
        text = text.replace('## Block 7 — sampled labels (terminal n07b review; block still partial)',
                            '## Block 7 — sampled labels (terminal n07b review)')
    # Do not overwrite an owner edit made while this pass was preparing its text.
    if summary.read_text() != original_text:
        raise RuntimeError('SUMMARY changed during publish; rerun publication against current owner text')
    tmp = summary.with_suffix('.tmp'); tmp.write_text(text); tmp.replace(summary)
    latest.write_text(json.dumps({'run':a.run,'snapshot_utc':result['snapshot_utc']},indent=1))
    ready = a.shared / 'results/READY'
    if gate['ready']:
        ready.write_text(f'All 16 sections final for delivery in SUMMARY.md; named gaps and scientific limitations are retained (n93 pass {a.run}, snapshot {result.get("snapshot_utc")}).\n')
    elif ready.exists():
        shutil.copyfile(ready, dest / 'READY-superseded.txt')
        ready.unlink()
    if gate['ready']:
        (dest / 'REQUEUE-N90.json').write_text(json.dumps({'request': 'requeue n90 for formal close', 'run': a.run}))
    print(json.dumps({'run': a.run, 'sections_final': final_n, 'ready': ready.exists()}))


if __name__ == '__main__':
    main()
