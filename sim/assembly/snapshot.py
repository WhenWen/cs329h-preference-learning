"""I/O-only snapshot and Markdown assembly; scientific reductions run in render.py."""
import gzip, argparse, collections, datetime, json, pathlib, shutil, math

ROOT = pathlib.Path(__file__).resolve().parent

def clean(x):
    if isinstance(x,float) and not math.isfinite(x): return None
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list): return [clean(v) for v in x]
    return x

LARGE=20000  # bytes of JSON per metric/state value; one theory check (r13450) stored a 24.7 MB state blob


def slim(r):
    """Keep every scalar and small value; replace oversized ones by a recorded drop so the code bundle stays small."""
    for field in ('metrics','state_variables'):
        d=r.get(field)
        if not isinstance(d,dict): continue
        big=[k for k,v in d.items() if len(json.dumps(v,default=str))>LARGE]
        if big:
            r[field]={k:v for k,v in d.items() if k not in big}
            r[field]['_assembly_dropped_large_keys']=big
    return r


def main():
    p=argparse.ArgumentParser();p.add_argument('--records',type=pathlib.Path,required=True);p.add_argument('--shared',type=pathlib.Path,required=True)
    p.add_argument('--pass-name',default='pass-j0162');p.add_argument('--no-summary',action='store_true');a=p.parse_args()
    dest=ROOT/'inputs';dest.mkdir(exist_ok=True)
    raw=[json.loads(s) for s in (a.records/'ledger.jsonl').read_text().splitlines()]
    fields=['id','node','arm','status','commit','command','metrics','state_variables','flags','predictions','submitted_at']
    rows=clean([slim({k:r.get(k) for k in fields}) for r in raw])
    (dest/'ledger.json.gz').write_bytes(gzip.compress(json.dumps(rows,separators=(',',':'),allow_nan=False).encode(), mtime=0))
    (dest/'ledger.json').unlink(missing_ok=True)
    blocks=json.loads((ROOT/'blocks.json').read_text())
    inventory=[]
    for f in sorted((a.shared/'results').rglob('*')):
        if f.is_file() and 'rolling' not in f.relative_to(a.shared).parts:
            inventory.append({'path':str(f.relative_to(a.shared)),'bytes':f.stat().st_size,'mtime_ns':f.stat().st_mtime_ns})
    (dest/'inventory.json').write_text(json.dumps(inventory,indent=2))
    notes=dest/'owner_sections';notes.mkdir(exist_ok=True)
    for f in (a.shared/'results/sections').glob('*.md'):shutil.copyfile(f,notes/f.name)
    for rel in ['block4/block4_groups.csv','block4/block4_lambda.csv','block5/r0773_pooled_review.json','07b/r2194-early-summary.json','n12b/category-review.csv','10/r1032/graph_results.csv','block8/review_j0095/decision.json']:
        f=a.shared/'results'/rel
        if f.exists():
            to=dest/'tables'/rel;to.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,to)
    now=datetime.datetime.now(datetime.timezone.utc).isoformat()
    for b in blocks:
        rs=[r for r in rows if r['node'] in b['nodes']]
        b['counts']=dict(collections.Counter(r['status'] for r in rs));b['run_ids']=[r['id'] for r in rs]
        b['done']=sum(r['status']=='done' for r in rs);b['total']=len(rs)
    manifest={'asof_utc':now,'blocks':blocks,'ledger_last_id':rows[-1]['id'],'source':'ledger snapshot plus shared/results inventory; counts are submissions including controls/retries, not unique grid completion','figure_state':'pending CPU rendering'}
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
    published=a.shared/'results/rolling'/a.pass_name;published.mkdir(parents=True,exist_ok=True)
    for name in ['ledger.json.gz','inventory.json','manifest.json']:shutil.copyfile(dest/name,published/name)
    summary=a.shared/'results/SUMMARY.md'
    if summary.exists() and not (published/'SUMMARY-before.md').exists():shutil.copyfile(summary,published/'SUMMARY-before.md')
    if a.no_summary:
        print(json.dumps({'sections':len(blocks),'asof':now,'ledger_rows':len(rows),'snapshot':str(published)}))
        return
    intro=f'''# Rolling experimental results\n\nSnapshot: {now}; ledger through {rows[-1]['id']}. This is a partial research assembly, not a completion certificate. Every section is current with the available snapshot, including missing artifacts. Counts below are completed/submitted ledger arms in the listed node scope (controls, retries and follow-ups included); they do not certify frozen-grid coverage. R5–R7 also show exploratory checks separately.\n\nMeasured values come from the linked shared results. Derived quantities are identified. Confidence is conditional on the tested settings; missing evidence leaves the preregistered prior unchanged. Population runs are deterministic; no between-seed variability is claimed.\n\nStrict agreement counts unresolved eligible cells as nonmatches. Resolved-only agreement excludes them. Missing denominators are reported as unavailable, never inferred from an optimistic bound. Arm-level scores with different definitions are not pooled. No campaign-wide agreement is asserted before deduplicated cell coverage is available.\n\nAll-ledger source: [ledger snapshot](rolling/pass-j0162/ledger.json). [Table inventory](rolling/pass-j0162/inventory.json) indexes all available block artifacts; [manifest](rolling/pass-j0162/manifest.json) records section scope and arm IDs. Prior detailed sections remain in [the preserved summary](rolling/pass-j0162/SUMMARY-before.md) and results/sections/.\n'''
    sections=[]
    for b in blocks:
        count=', '.join(f'{k}: {v}' for k,v in b['counts'].items()) or 'no formal production submissions'
        state=f"partial: {b['done']} of {b['total']} submitted arms done" if b['total'] else 'partial: 0 of planned production arms done (production denominator not yet submitted)'
        if b.get('final'):
            state=f"final; {b['done']} of {b['total']} submitted ledger arms done (historical failures retained in count)"
        text=f"\n<!-- rolling:{b['id']}:start -->\n## {b['title']}\n\n**Status:** {state}. Scope: {', '.join(b['nodes'])}; {count}. {b.get('scope_note','')}\n\n**Question/setup:** {b['setup']}\n\n**Measured evidence:** {b['evidence']}\n\n**Label agreement, strict | resolved-only:** {b['agreement']}\n\n**Prereg verdict:** {b['verdict']}\n\n**Confidence and remaining work:** {b['remaining']}\n\n**Figure:** {b.get('existing_figure','Pending: one CPU pass will render figures/rolling-'+b['id']+'.png and .pdf from the committed snapshot.')}\n\n**Sources:** {b['sources']}. Per-arm metrics, states, flags and run IDs: [ledger snapshot](rolling/pass-j0162/ledger.json); full source files: [inventory](rolling/pass-j0162/inventory.json).\n<!-- rolling:{b['id']}:end -->\n"
        sections.append(text)
    deviations=(ROOT/'deviations.md').read_text()
    new=intro+''.join(sections)+'\n'+deviations
    if summary.exists() and '<!-- rolling:1:start -->' in summary.read_text():
        # Existing generated sections are replaced only when their rendered content changes.
        old=summary.read_text()
        import re
        for b,section in zip(blocks,sections):
            pattern=rf'\n<!-- rolling:{re.escape(b["id"])}:start -->.*?<!-- rolling:{re.escape(b["id"])}:end -->\n'
            found=re.search(pattern,old,re.S)
            if found and found.group()!=section:old=old[:found.start()]+section+old[found.end():]
        first=old.index('\n<!-- rolling:');last=old.index('\n## Disclosed deviations')
        new=intro+old[first:last]+'\n'+deviations
    tmp=summary.with_suffix('.tmp');tmp.write_text(new);tmp.replace(summary)
    print(json.dumps({'sections':len(blocks),'asof':now,'ledger_rows':len(rows),'summary':str(summary)}))

if __name__=='__main__':main()
