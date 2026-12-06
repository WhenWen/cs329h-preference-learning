"""Revision91 pooled read: retain every original cell and overlay successful continuations."""
import argparse,csv,gzip,hashlib,json,math,os,time
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from sim.n23.prepare import fetch
from sim.n16b import driver as d
from sim.n23.dynamics import STATE


def classify(r):
    # Revision91: an unresolved trajectory is never given a failure mechanism.
    if not r.get('resolved'):
        return dict(category='unresolved',mechanism=None,certified_theory_miss=False,certified_coexistence=False,
                    evidence='Unresolved remains outside the disagreement denominator')
    if r.get('agree'):
        return dict(category='agreeing_resolved',mechanism=None,certified_theory_miss=False,certified_coexistence=False,
                    evidence='Original qualified trajectory label agrees with theory')
    return dict(category='disagreeing_resolved',mechanism='undiagnosed',certified_theory_miss=False,certified_coexistence=False,
                evidence='Saved endpoints and scalar tail ranges do not establish escape, periodic recurrence, or a genuine local contradiction')


def counts(rows):
    n=len(rows);resolved=sum(bool(r.get('resolved')) for r in rows);agree=sum(bool(r.get('agree')) for r in rows)
    return dict(cells=n,resolved=resolved,agree=agree,unresolved=n-resolved,resolved_disagreements=resolved-agree,
                strict_agreement=agree/n if n else None,resolved_only_agreement=agree/resolved if resolved else None)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',required=True);ap.add_argument('--final',action='store_true');a=ap.parse_args();start=time.monotonic()
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(Path(a.sources).read_text())
    with gzip.open('sim/n23/data/production.json.gz','rt') as f:matrices=json.load(f)['matrices']
    parents={};parent_hashes={};joined=[]
    if manifest.get('mixture_parent'):
        receipt=manifest['mixture_parent']
        for name in receipt['files']:
            raw=fetch(receipt['store'].rstrip('/')+'/keep/run/'+name);parent_hashes[name]=hashlib.sha256(raw).hexdigest()
            for line in raw.splitlines():
                if not line.strip():continue
                r=json.loads(line);key=(r['rank'],r['tau_index'],r['alpha_index'],r['start'])
                assert key not in parents,key
                parents[key]=r
    original=defaultdict(Counter);original_hashes={};seen=set();previously_resolved=set();original_labels={};confusion=Counter();original_states={k:[] for k in STATE};unresolved=Counter()
    def read(s):
        raw=fetch(s['store'].rstrip('/')+'/keep/run/cells.jsonl')
        return s,hashlib.sha256(raw).hexdigest(),[json.loads(l) for l in raw.splitlines() if l.strip()]
    with ThreadPoolExecutor(16) as pool:
        for i,(source,sha,rows) in enumerate(pool.map(read,manifest['originals'])):
            original_hashes[source['run']]=sha
            for r in rows:
                if r.get('label')=='pending_parent':
                    ai=int(np.argmin(abs(d.ALPHAS-r['alpha'])));pr=parents[(r['rank'],8,ai,r['start'])]
                    r=dict(r,label='parent_unresolved' if pr.get('t_end',0)<1e7 or pr.get('wall') or pr.get('error') else 'parent_tail_unresolved',resolved=False,agree=False)
                    joined.append(dict(matrix=r['matrix'],cell_key=r['cell_key'],parent=pr,note='Completed parent joined; endpoint-only 1e-3 criterion cannot certify n23 two-decade 1e-7 tail rule'))
                key=(r['matrix'],r['cell_key']);assert key not in seen;seen.add(key)
                assert not r.get('agree') or r.get('resolved'),key
                label=(r.get('theory','unqualified'),r.get('label','unresolved'),r['start']);original_labels[key]=label;confusion[label]+=1
                if not r.get('resolved'):unresolved[r.get('unresolved_reason') or r.get('label','unresolved')]+=1
                for k in STATE:
                    if isinstance(r.get(k),(float,int)) and np.isfinite(r[k]):original_states[k].append(r[k])
                if r.get('resolved'):previously_resolved.add(key)
                for src in ['pooled']+matrices[r['matrix']]['sources']:
                    c=original[(src,r['start'])];c['cells']+=1;c['resolved']+=bool(r.get('resolved'));c['agree']+=bool(r.get('agree'))
            if i%50==0:d.progress(out,.6*(i+1)/len(manifest['originals']),original_arms=i+1)
    assert len(seen)==len(matrices)*3*25*2*6
    with gzip.open(out/'reserved-parent-rows.jsonl.gz','wt') as f:
        for row in joined:f.write(json.dumps(d.clean(row),allow_nan=False)+'\n')
    rows=[];extension_seen=set();categories=Counter()
    with gzip.open(out/'extended-fates.jsonl.gz','wt') as f:
        with ThreadPoolExecutor(16) as pool:
            for i,(source,sha,rr) in enumerate(pool.map(read,manifest['extensions'])):
                for r in rr:
                    key=(r['matrix'],r['cell_key']);assert key in seen and key not in extension_seen and key not in previously_resolved;extension_seen.add(key)
                    assert r['parent_cells_sha256']==original_hashes[r['parent_run']]
                    assert r['matrix_sha256']==matrices[r['matrix']]['matrix_sha256']
                    assert not r.get('agree') or r.get('resolved'),key
                    confusion[original_labels[key]]-=1
                    confusion[(r.get('theory','unqualified'),r.get('label','unresolved'),r['start'])]+=1
                    diagnosis=classify(r);row=dict(r,extension_run=source['run'],diagnosis=diagnosis)
                    rows.append(row);categories[diagnosis['category']]+=1;f.write(json.dumps(d.clean(row),allow_nan=False)+'\n')
                d.progress(out,.6+.35*(i+1)/len(manifest['extensions']),extension_arms=i+1)
    if not rows:raise RuntimeError('No extension observations')
    groups=[]
    for src in ['pooled','n16b','n16c','n16g','n11','n17b','n19']:
        for initial in ['small','large']:
            ss=[r for r in rows if r['start']==initial and (src=='pooled' or src in matrices[r['matrix']]['sources'])]
            c=original[(src,initial)];m=counts(ss)
            # Every extension replaces an originally unresolved cell: original denominator is fixed.
            total=c['cells'];good=c['agree']+m['agree'];resolved=c['resolved']+m['resolved']
            groups.append(dict(source=src,start=initial,original_cells=total,original_resolved=c['resolved'],original_agree=c['agree'],
                original_strict=c['agree']/total if total else None,extension_cells=m['cells'],extension_resolved=m['resolved'],
                extension_unresolved=m['unresolved'],extension_agree=m['agree'],extension_resolved_disagreements=m['resolved_disagreements'],
                updated_strict=good/total if total else None,updated_resolved_only=good/resolved if resolved else None,
                updated_unresolved=total-resolved,updated_agree=good,updated_resolved=resolved,updated_disagree=resolved-good))
    with (out/'extension-agreement.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(groups[0]));w.writeheader();w.writerows(groups)
    d.write(out/'fate-counts.json',dict(categories=categories,excluded=manifest['excluded'],extension_arms=len(manifest['extensions']),
             note='Revision91: only disagreeing resolved cells receive a mechanism, undiagnosed if C5 evidence is insufficient. Unresolved cells never receive failure mechanisms. Failed shards excluded; original denominator retained.'))
    d.write(out/'source-manifest.json',dict(originals=manifest['originals'],extensions=manifest['extensions'],excluded=manifest['excluded'],original_payload_hashes=original_hashes,mixture_parent=manifest.get('mixture_parent'),mixture_parent_hashes=parent_hashes))
    d.write(out/'label-counts.json',[dict(theory=k[0],observed=k[1],start=k[2],cells=v) for k,v in sorted(confusion.items()) if v])
    d.write(out/'original-unresolved-reasons.json',dict(unresolved))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(19,5));labels=['n16b','n16c','n16g','n11','n17b','n19'];x=np.arange(len(labels))
    gg=[next(g for g in groups if g['source']==s and g['start']=='small') for s in labels]
    axs[0].bar(x-.18,[g['original_strict'] or 0 for g in gg],.36,label='Original strict',color='#0072B2')
    axs[0].bar(x+.18,[g['updated_strict'] or 0 for g in gg],.36,label='With completed extensions',color='#009E73')
    axs[0].plot(x,[g['updated_resolved_only'] or 0 for g in gg],color='#D55E00',marker='o',label='Resolved only')
    axs[0].set(xticks=x,xticklabels=labels,ylim=(0,1.05),ylabel='Agreement / original small-start cells');axs[0].legend(frameon=False)
    base=np.zeros(len(labels))
    for key,label,color in [('extension_agree','Agreeing resolved','#009E73'),('extension_resolved_disagreements','Disagreeing resolved','#D55E00'),('extension_unresolved','Unresolved','#999999')]:
        vals=np.array([g[key] for g in gg]);axs[2].bar(x,vals,bottom=base,label=label,color=color);base+=vals
    axs[2].set(xticks=x,xticklabels=labels,ylabel='Extended small-start cells')
    axs[2].set_title('Completed extensions only');axs[2].legend(frameon=False)
    base=np.zeros(len(labels))
    for key,label,color in [('updated_agree','Agreeing resolved','#009E73'),('updated_disagree','Disagreeing resolved','#D55E00'),('updated_unresolved','Unresolved','#999999')]:
        vals=np.array([g[key] for g in gg]);axs[1].bar(x,vals,bottom=base,label=label,color=color);base+=vals
    axs[1].set(xticks=x,xticklabels=labels,ylabel='All original small-start cells',title='Fixed denominator; failures stay unresolved');axs[1].legend(frameon=False);fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'n23-extension-panel.{ext}',dpi=180)
    small=[r for r in rows if r['start']=='small'];m=counts(small)
    state={k:float(np.median(v)) if v else None for k,v in original_states.items()}
    metrics={'extension_'+k:v for k,v in m.items()}
    metrics.update(extension_cells=len(rows),extension_small_cells=len(small),extension_arms=len(manifest['extensions']),excluded_extension_arms=len(manifest['excluded']),reserved_parent_joined=len(joined))
    if a.final:
        g=next(g for g in groups if g['source']=='pooled' and g['start']=='small')
        lg=next(g for g in groups if g['source']=='pooled' and g['start']=='large')
        metrics.update(label_agreement=g['updated_strict'],pooled_resolved_only_agreement=g['updated_resolved_only'],
            cells_small=g['original_cells'],resolved_small=g['updated_resolved'],unresolved_small=g['updated_unresolved'],
            cells_resolved=g['updated_resolved'],cells_agree=g['updated_agree'],cells_unresolved=g['updated_unresolved'],
            resolved_disagreements_small=g['updated_disagree'],original_label_agreement=g['original_strict'],
            original_cells_resolved=g['original_resolved'],label_agreement_large=lg['updated_strict'],
            resolved_only_agreement_large=lg['updated_resolved_only'],unresolved_large=lg['updated_unresolved'])
    else:
        metrics.update(label_agreement=m['strict_agreement'],pooled_resolved_only_agreement=m['resolved_only_agreement'])
    d.write(out/'result.json',dict(metrics=metrics,state=state,cost=2*(time.monotonic()-start)/3600,tracking_url='',
        state_scope='Medians of original observations; extensions retained separately in raw fate rows'))
    d.progress(out,1,**metrics)
if __name__=='__main__':main()
