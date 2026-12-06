"""CPU delivery layer: report finality is separate from experiment completion."""
import copy
import gzip
import json
import os
from pathlib import Path
import re
import shutil

HERE=Path(__file__).resolve().parent
NAMED=('r0346','r0576','r7569','r7608','r7850','r13455','r13538')
BLOCK_NODES={'3':'n03','11':'n11','R6':'n17'}
NODES=set(BLOCK_NODES.values())|{'n16i'}


def finalize_status(status, blockers, evidence):
    if evidence['revision'] < 102 or set(evidence['authorized_nodes']) != NODES or not set(NAMED)<=set(evidence['named_arms']):
        raise ValueError('Revision-102 authority or named missing arms incomplete')
    result=copy.deepcopy(status)
    for row in result:
        if row['block'] in BLOCK_NODES:
            row['final']=True
            row['delivery_basis']='measured results with named gaps'
            row['limitation']=(row.get('limitation') or '')+' Delivery final under plan rev 102; missing arms are named in the N100 delivery section, never imputed.'
    permitted={f'block {b} is not final' for b in BLOCK_NODES}
    left=[b for b in blockers if b not in permitted and not any(b.startswith(n+': ') for n in NODES)]
    return result,left


def main():
    out=Path(os.environ['LOOP_RUN_DIR']);res=out/'results'
    evidence=json.loads((HERE/'inputs/delivery100/authorization.json').read_text())
    ledger=json.loads(gzip.decompress((HERE/'inputs/ledger.json.gz').read_bytes()))
    by={r['id']:r for r in ledger}
    gate=json.loads((res/'n93-readiness.json').read_text())
    old_status=json.loads((res/'n93-block-status.json').read_text())
    status,blockers=finalize_status(old_status,gate['blockers'],evidence)
    # Required evidence still has to exist, independent of delivery authorization.
    for node in NODES:
        if not any(r['node']==node and r['status']=='done' and not r.get('flags') and r.get('metrics') for r in ledger):
            raise RuntimeError('No measured evidence for '+node)
    for block in BLOCK_NODES:
        if not json.loads((res/f'block-{block}-arms.json').read_text()):
            raise RuntimeError('No block source rows: '+block)
        for ext in ['png','pdf']:
            if not (out/'figures'/f'rolling-{block}.{ext}').is_file():raise RuntimeError('Missing block figure')
    (res/'n93-block-status.json').write_text(json.dumps(status,indent=2))
    for row in gate['closing_nodes']:
        if row['node'] in NODES:
            row['final']=True
            row['delivery_basis']='plan rev 102: measured results with named gaps; experiment status preserved'
    gate.update(ready=not blockers,blockers=blockers,delivery_authorization='plan rev 102',
                owner_review_must_remain_open=bool(blockers),named_arms=evidence['named_arms'])
    for name in ['n93-readiness.json','n100-closing-status.json']:(res/name).write_text(json.dumps(gate,indent=2))
    shutil.copytree(HERE/'inputs/delivery100',res/'n100-delivery-sources',dirs_exist_ok=True)
    campaign=json.loads((res/'n93-campaign-agreement.json').read_text())
    pooled={r['node']:r for r in campaign['by_node']}
    lines=['## N100 final delivery — measured results with named missing arms','',
           'This pass implements plan revision 102 after the 06:30 PST delivery time. All 16 sections are final for delivery; '
           'this does not mean every experiment finished. Running and queued arms remain running or queued. '
           'Missing results are neither imputed nor counted as agreement. The 05:15 frozen snapshot and registered scores are preserved.','',
           '[Authority, exact setup and q0090](n100-delivery-sources/authorization.json). '
           '[Complete closing inventory](n100-closing-status.json).','',
           '| section | measured strict agreement on completed eligible cells | resolved-only on completed eligible cells | missing arms at snapshot |',
           '|---|---|---|---|']
    for block,node in BLOCK_NODES.items():
        p=pooled[node]
        missing=', '.join(r for r in NAMED if evidence['named_arms'][r]['node']==node and evidence['named_arms'][r]['status']!='done') or 'none of the named arms'
        lines.append(f"| {block} ({node}) | {p['strict_matches']}/{int(p['cells'])} = {p['strict']:.6f} | {p['resolved_matches']}/{int(p['resolved_cells'])} = {p['resolved_only']:.6f} | {missing} |")
    lines += ['', 'DERIVED: these are pooled cell counts in the existing campaign audit, restricted to eligible completed evidence; '
              'the unresolved cells inside those completed tables remain in the strict denominator. The omitted arms prevent a full-grid conclusion. '
              'The tables retain their original small/large-start conventions and are not pooled as independent observations.','',
              '| named arm | node | status | reported scheduler progress (not scientific completion) |','|---|---|---|---|']
    for run in NAMED:
        r=evidence['named_arms'][run]
        lines.append(f"| {run} | {r['node']} | {r['status']} | {r.get('progress')} |")
    lines += ['', '### Precision evidence: n16i final with an unavailable full-panel read','',
              'MEASURED r21182 compares CPU/Hugging Face fp32 with H100/vLLM bf16 on 21 AlpacaEval instructions per judge '
              '(four judges). It changes hardware, backend and precision together; it is not a precision-only causal estimate and '
              'does not replace the missing 160-item MT-Bench 0.8B panel r13455 or its queued reader r13538.','',
              '| judge | instructions | pooled pair outcome-change share | prompts with cyclic-flag changes |','|---|---|---|---|']
    precision=json.loads((HERE/'inputs/delivery100/r21182-result.json').read_text())
    for judge,p in precision['state']['per_judge'].items():
        lines.append(f"| {judge} | {p['items']} | {p['share_pairs_xu_outcome_changed']:.6f} | {p['cyclic_flag_flips']}/{p['items']} |")
    lines += ['', '[Saved r21182 metrics and units](n100-delivery-sources/r21182-result.json). '
              'The completed large-judge second-precision contrasts and eight-trace contrasts remain in '
              '[n22’s per-panel table](n99-sources/n22-precision-and-trace.csv). The unavailable primary n16i statistic is unmeasured, not zero.','',
              '### q0090 supersedes unequal-coverage accuracy comparisons','',
              'The older n27 p27b “failed” verdict is provisional until the saved-prediction paired reader supplies a '
              'paired cyclic-prompt accuracy difference. Registered historical scores remain unchanged. Each comparison must use '
              'the same resolved prompts, report the paired n and prompt-bootstrap 95% interval, and show every rule’s coverage. '
              'Full-panel Borda must come directly from every judge matrix, independent of solver failures. Unequal-subset '
              'conditional means are coverage-dependent descriptive measurements, not a between-rule accuracy comparison. '
              'The paired reader is unavailable in this snapshot; no paired result is imputed.','',
              '### Preserved scientific qualifications','',
              'q0083–q0089 remain in force: the shared network converged with and without averaging; no stabilization benefit was demonstrated. '
              'The n23 figure separates fixed-point convergence, local growth, sustained nonlinear fate and unresolved cells. '
              'Its resolved-only score is local-stability agreement; the local-growth resolution rule uses the predicted sign. '
              'n25’s headline exclusion is the maximum over 8 judges (with the median and per-judge cyclic-instruction denominators). '
              'n22’s robustness is the median of 25 conditional panel shares; zero observed events do not imply zero population prevalence.','',
              '### After the 06:30 delivery','',
              'Later arrivals from the named arms are appended below as after-delivery evidence. They do not silently reopen a verdict; '
              'any changed verdict is recorded with its old and new value and source. No running arm is cancelled.','',
              'Confidence exceeds 99% in the deterministic copied counts and bookkeeping conditional on the definitions. '
              'No stronger confidence in unmeasured cells or general nonlinear convergence is claimed.']
    late=[r for r in NAMED if evidence['named_arms'][r]['status']=='done']
    if late:
        lines += ['', '| after-delivery arm | result |','|---|---|']
        for run in late:lines.append(f"| {run} | measured result saved in n100-delivery-sources/authorization.json; audit current block tables |")
    (res/'n100-assembly.md').write_text('\n'.join(lines)+'\n')
    # Make the current assembly tables consistent; retain earlier evidence in archived sources.
    md=(res/'n93-assembly.md').read_text()
    md=re.sub(r'### Block status \(\d+ of 16 final\)', '### Block status (16 of 16 final for delivery)',md)
    for b in BLOCK_NODES:md=md.replace(f'| {b} | partial |',f'| {b} | final with named gaps |')
    md=md.replace('held so far (pending final n03 read)','held in completed controls; delivery final with named gaps')
    md=md.split('\n### Completion blockers')[0]+'\n### Delivery qualifications\n\nSee the N100 final-delivery section for named missing arms and unmeasured verdicts.\n'
    def qualify(text):
        return '\n'.join(line.replace('| failed |','| provisional (q0090; historical failed retained) |') if 'p27b' in line else line for line in text.splitlines())+'\n'
    (res/'n93-assembly.md').write_text(qualify(md))
    n97=res/'n97-assembly.md'
    text=n97.read_text().split('### READY gate (n97, q0068)')[0]
    text+='### READY gate (revision 102)\n\nDelivery final with named gaps; see N100 for the authorized omissions.\n'
    n97.write_text(qualify(text))
    preds=json.loads((res/'n93-predictions.json').read_text())
    for row in preds['node_predictions']:
        if row['id']=='p27b':
            row['registered_verdict']=row['verdict'];row['verdict']='provisional pending q0090 paired reader'
    (res/'n93-predictions.json').write_text(json.dumps(preds,indent=2))
    result_path=out/'result.json';result=json.loads(result_path.read_text())
    result['metrics'].update(sections_final=sum(r['final'] for r in status),ready=gate['ready'],n100_blockers=len(blockers),
                             closing_nodes_final=sum(r['final'] for r in gate['closing_nodes']),delivery_named_arms=len(NAMED))
    result['state'].update(n100_delivery_revision=102,n100_lifecycle='delivery final with named gaps',
                           n100_closing_nodes=gate['closing_nodes'],q0090='provisional; paired reader unavailable')
    result_path.write_text(json.dumps(result,indent=2,allow_nan=False))
    with (out/'progress.jsonl').open('a') as f:f.write(json.dumps({'fraction':1,'metrics':result['metrics']})+'\n')
    print(json.dumps({'sections_final':result['metrics']['sections_final'],'ready':gate['ready'],'blockers':blockers}))


if __name__=='__main__':main()
