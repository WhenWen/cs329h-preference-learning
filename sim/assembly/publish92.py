"""Publish an n92 CPU pass into shared/ (file I/O and string edits only).

  rloop fetch RUN 'keep/run/*' 'result.json' 'progress.jsonl' --to DIR
  python3 sim/assembly/publish92.py --shared SHARED --run RUN --fetched DIR

DIR may hold keep/run/{figures,results} or figures/ and results/ at its root (rloop fetch layouts differ).
Updates per block: the **Status:** line (final/partial with arm counts and open extensions), a
'**What the evidence says:**' paragraph, the figure link; inserts the n92 tables between n92 markers after the intro.
Creates results/READY only when all 15 blocks are final.
"""
import argparse, json, pathlib, re, shutil

ROOT = pathlib.Path(__file__).resolve().parent


def find(base, name):
    hits = sorted(base.rglob(name))
    return hits[0] if hits else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--shared', type=pathlib.Path, required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--fetched', type=pathlib.Path, required=True)
    a = p.parse_args()
    md = find(a.fetched, 'n92-assembly.md'); assert md, 'n92-assembly.md missing from fetched outputs'
    resdir = md.parent; figdir = resdir.parent / 'figures'
    result = json.loads(find(a.fetched, 'result.json').read_text())
    status = json.loads((resdir / 'n92-block-status.json').read_text())
    dest = a.shared / 'results/rolling' / a.run; dest.mkdir(parents=True, exist_ok=True)
    for f in resdir.glob('*'): shutil.copyfile(f, dest / f.name)
    shutil.copyfile(find(a.fetched, 'result.json'), dest / 'result.json')
    for f in figdir.glob('*'):
        assert f.stat().st_size > 1000; shutil.copyfile(f, a.shared / 'figures' / f.name)
    spec = {b['id']: b for b in json.loads((ROOT / 'blocks92.json').read_text())['blocks']}
    summary = a.shared / 'results/SUMMARY.md'; text = summary.read_text()
    final_n = sum(s['final'] for s in status)
    for s in status:
        key = s['block']; begin = f'<!-- rolling:{key}:start -->'; end = f'<!-- rolling:{key}:end -->'
        if begin not in text: continue
        left, rest = text.split(begin, 1); section, right = rest.split(end, 1)
        counts = ', '.join(f'{k}: {v}' for k, v in (s['counts'] or {}).items())
        core = ', '.join(f'{k} {v}' for k, v in s['core'].items())
        open_ext = ', '.join(s['open_extensions']) or 'none'
        held = f" Held open: {s['hold']}." if s.get('hold') else ''
        line = (f"**Status:** {'FINAL' if s['final'] else 'PARTIAL'}{held} (n92 pass {a.run}, snapshot {result.get('snapshot_utc')}, ledger through "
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
        fig = (f"**n92 figure:** [rolling panel](../figures/rolling-{key}.png) ([PDF](../figures/rolling-{key}.pdf)), "
               f"re-rendered by {a.run}; [arm table](rolling/{a.run}/block-{key}-arms.json).")
        if '**n92 figure:**' in section:
            section = re.sub(r'\*\*n92 figure:\*\*[^\n]*', lambda m: fig, section, count=1)
        else:
            section = section.rstrip('\n') + f'\n\n{fig}\n'
        text = left + begin + section + end + right
    frag = (f"<!-- n92:start -->\n## Campaign overview (n92 pre-report pass, {a.run})\n\n"
            f"**{final_n} of 15 blocks final.** " +
            ('Every block is final; READY created.' if final_n == 15 else
             'Still partial: ' + ', '.join(s['block'] for s in status if not s['final']) + '. READY is absent.') +
            f" Figure: [campaign agreement by node](../figures/n92-campaign-agreement.png) ([PDF](../figures/n92-campaign-agreement.pdf)).\n\n"
            + md.read_text() + "<!-- n92:end -->\n")
    if '<!-- n92:start -->' in text:
        text = re.sub(r'<!-- n92:start -->.*?<!-- n92:end -->\n', lambda m: frag, text, count=1, flags=re.S)
    else:
        i = text.index('\n<!-- rolling:1:start -->'); text = text[:i] + '\n' + frag + text[i:]
    tmp = summary.with_suffix('.tmp'); tmp.write_text(text); tmp.replace(summary)
    ready = a.shared / 'results/READY'
    if final_n == 15:
        ready.write_text(f'All 15 blocks final in SUMMARY.md (n92 pass {a.run}, snapshot {result.get("snapshot_utc")}).\n')
    print(json.dumps({'run': a.run, 'sections_final': final_n, 'ready': ready.exists()}))


if __name__ == '__main__':
    main()
