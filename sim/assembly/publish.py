"""Publish the completed CPU figure pass using filesystem I/O only."""
import argparse,json,pathlib,shutil

def main():
    p=argparse.ArgumentParser();p.add_argument('--shared',type=pathlib.Path,required=True);p.add_argument('--run',required=True);p.add_argument('--fetched',type=pathlib.Path,required=True);a=p.parse_args()
    result=json.loads((a.fetched/'result.json').read_text())
    assert result['metrics']['sections_present']==15 and result['metrics']['figure_pairs']>=15
    figure_manifest=json.loads((a.fetched/'results/figure-manifest.json').read_text())
    tabledest=a.shared/'results/rolling'/a.run;tabledest.mkdir(parents=True,exist_ok=True)
    for f in (a.fetched/'results').glob('*'):shutil.copyfile(f,tabledest/f.name)
    for name in ['result.json','progress.jsonl']:
        if (a.fetched/name).exists():shutil.copyfile(a.fetched/name,tabledest/name)
    for f in (a.fetched/'figures').glob('*'):
        assert f.stat().st_size>1000;shutil.copyfile(f,a.shared/'figures'/f.name)
    summary=a.shared/'results/SUMMARY.md';text=summary.read_text()
    for b in figure_manifest['figures']:
        key=b['block'];begin=f'<!-- rolling:{key}:start -->';end=f'<!-- rolling:{key}:end -->'
        affected=figure_manifest.get('updated_sections')
        if affected is not None and key not in affected:
            continue
        assert begin in text and end in text
        left,rest=text.split(begin,1);section,right=rest.split(end,1)
        lines=section.splitlines()
        for i,line in enumerate(lines):
            if line.startswith('**Figure:**'):
                new=f'**Figure:** [partial result panel](../figures/rolling-{key}.png) and [PDF](../figures/rolling-{key}.pdf), rendered by {a.run} from snapshot {figure_manifest["snapshot"]}.'
                if key=='1':new+=f' [F1 phase diagram](../figures/rolling-1-phase.png) and [PDF](../figures/rolling-1-phase.pdf); all 45 replacement tables, original tail labels.'
                if key=='R5':
                    new+=(' Coverage panel only; production scientific figure pending.' if not b['production_rows'] else ' Completed-shard rates only; full frozen-sample prevalence remains pending.')
                if 'Pending:' not in line:new+=' Prior figure: '+line.removeprefix('**Figure:** ')
                lines[i]=new
        lines.append(f'\n**Latest compiled table:** [all available completed arm metrics and measured states](rolling/{a.run}/block-{key}-arms.json). Controls, failed arms and superseded names are excluded from this table; the immutable ledger preserves them. No cross-arm mean is implied.')
        if key=='1':
            data=json.loads((tabledest/'f1-original-agreement.json').read_text())
            for row in data['scores']:
                lines.append(f'\n**Derived original-label score, start {row["start_size"]}:** strict {row["matches"]}/{row["cells"]} = {row["strict"]:.6f} | resolved-only {row["matches"]}/{row["resolved"]} = {row["resolved_only"]:.6f}. [Exact denominators](rolling/{a.run}/f1-original-agreement.json). This is not a revised C5 sign/growth score.')
        text=left+begin+'\n'.join(lines)+'\n'+end+right
    text+=f'\nFigure-pass receipt: [result](rolling/{a.run}/result.json), [figure/source manifest](rolling/{a.run}/figure-manifest.json). Measured assembly coverage sections_current_share={result["metrics"]["sections_current_share"]}; this measures section coverage at the snapshot, not completion of experiments. All scientific source tables remain versioned.\n'
    tmp=summary.with_suffix('.tmp');tmp.write_text(text);tmp.replace(summary)
    assert not (a.shared/'results/READY').exists(),'Another writer has created READY; inspect its provenance before any final claim'
    print(json.dumps({'published_run':a.run,'figure_pairs':result['metrics']['figure_pairs'],'sections':15,'ready':False}))

if __name__=='__main__':main()
