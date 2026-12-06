"""Agent-host file copying only; run after pass93 before each n99 CPU arm."""
import argparse, json, pathlib, shutil
HERE = pathlib.Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--shared', type=pathlib.Path, required=True)
    p.add_argument('--records', type=pathlib.Path, required=True)
    a = p.parse_args()
    out = HERE/'inputs/n99'; out.mkdir(parents=True, exist_ok=True)
    pairs = {
        'n23-label-counts.json':'n23/j0705/final-r24232/label-counts.json',
        'n23-extension-agreement.csv':'n23/j0705/final-r24232/extension-agreement.csv',
        'n23-result.json':'n23/j0705/final-r24232/result.json',
        'n22-precision-and-trace.csv':'n22/final-r24238/precision-and-trace.csv',
        'n22-zero-event-bounds.csv':'n22/final-r24238/zero-event-bounds.csv',
        'n22-zero-events.md':'n22/final-r24238/ZERO-EVENTS.md',
        'n22-result.json':'n22/final-r24238/result.json',
        'n25-table.csv':'n25/n25_e1_table_r24235.csv',
    }
    sources=[]
    for name, rel in pairs.items():
        src=a.shared/'results'/rel
        shutil.copyfile(src,out/name)
        sources.append(dict(file=name,source=str(src)))
    for run in ('r24235','r24240'):
        src=a.records/'runs'/run/'result.json'
        # Every numeric source must be retained beneath shared/results.
        shared=a.shared/'results/n99/sources'/run/'result.json'
        shared.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,shared)
        shutil.copyfile(shared,out/(run+'-result.json'))
        sources.append(dict(file=run+'-result.json',source=str(shared)))
    (out/'sources.json').write_text(json.dumps(sources,indent=2))

if __name__=='__main__': main()
