"""Read all saved assembly logs/results/progress on a CPU host."""
import json,re

def audit(source,out):
    records=[]
    for d in sorted((source/'assembly-runs').glob('*')):
        missing=[name for name in ['result.json','progress.jsonl','stdout.log','exit_code'] if not (d/name).exists()]
        result=json.loads((d/'result.json').read_text()) if (d/'result.json').exists() else {}
        progress=[json.loads(x) for x in (d/'progress.jsonl').read_text().splitlines() if x.strip()] if (d/'progress.jsonl').exists() else []
        log=(d/'stdout.log').read_text() if (d/'stdout.log').exists() else ''
        errorlines=[l for l in log.splitlines() if re.search(r'Traceback|HTTP[^\n]{0,12}(403|404|500)|PermissionDenied|No such file|Error:',l)]
        fractions=[x.get('fraction',0) for x in progress]
        records.append(dict(run=d.name,missing=missing,exit_code=(d/'exit_code').read_text().strip() if (d/'exit_code').exists() else None,
            error_lines=errorlines,progress_lines=len(progress),progress_monotone=all(b>=a for a,b in zip(fractions,fractions[1:])),
            tests_passed='regression checks passed' in log,metrics=result.get('metrics'),
            interpretation='r6926 denominator implementation superseded; no scientific comparison' if d.name=='r6926' else 'assembly only; no simulation'))
    (out/'n93-assembly-run-audit.json').write_text(json.dumps(records,indent=1))
    assert records and any(r['run']=='r7158' and not r['missing'] and not r['error_lines'] for r in records)
    return records
