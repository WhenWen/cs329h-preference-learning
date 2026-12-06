"""CPU-only unit audit. Never falls back to a median of production arms.

Missing source units remain pending and block certification of the full rescore.
Existing independent cell readers are sufficient statistics, explicitly distinguished
from fresh reductions of raw cells; neither is a new dynamics experiment.
"""
import csv, json, math, statistics, operator, re
from pathlib import Path
OPS={'>=':operator.ge,'>':operator.gt,'<=':operator.le,'<':operator.lt,'==':operator.eq}
# Counts/extrema are associative across shards; mean/median summaries are not.
EXTREMA={'max_modulus_error','t4b_violations','t5a_violations','dpo_nonconvergent',
         'definite_unstable_cells','ema_reopen_cells','bistable_cells','sup_Q_max',
         'oscillation_amplitude','sections_current_share','sections_final','certified'}
POOLED_LABEL={'n01','n02','n03','n04','n04c','n11','n14','n15','n17'}


def verdict(value, q):
    if value is None: return 'pending'
    if isinstance(value,list):
        states=[OPS[q['op']](x,q['value']) for x in value]
        return ('held' if states[0] else 'failed') if states[0]==states[1] else 'pending'
    return 'held' if OPS[q['op']](value,q['value']) else 'failed'


def judge_bounds(report, lower, upper):
    judges=['Qwen/Qwen2.5-'+x+'-Instruct' for x in ['1.5B','3B','7B','14B','32B','72B']]
    judges+=['microsoft/Phi-3.5-mini-instruct','allenai/OLMo-2-1124-7B-Instruct']
    out=[]
    for judge in judges:
        lo=hi=0
        for dataset,n in [('mt',160),('alpaca',200)]:
            found=[r for r in report['summary'] if r['judge']==judge and r['dataset']==dataset]
            assert len(found)<=1, 'duplicate judge stratum'
            if found:
                r=found[0];assert r['requested_items']==n
                lo+=n*r[lower];hi+=n*r[upper]
            else: hi+=n
        out.append({'judge':judge,'lower':lo/360,'upper':hi/360})
    return [statistics.median(x['lower'] for x in out),statistics.median(x['upper'] for x in out)],out


def audit(preds, rows, nodes, campaign, scored_rows, source_dir):
    source_dir=Path(source_dir)
    history={}
    for r in scored_rows: history.setdefault((r['node'],r['id']),[]).append(r)
    by={r['node']:r for r in campaign['by_node']}
    results=[]
    def read(name):
        f=source_dir/name
        return json.loads(f.read_text()) if f.exists() else None
    registry=read('registry.json') or {}
    for q in preds:
        node=q['node'];pid=q['id'];m=q['metric'];st=nodes.get(node,{}).get('status')
        old=history.get((node,pid),[])
        last=old[-1] if old else {}
        first=old[0] if old else {}
        rs={}
        for r in rows:
            if r['node']==node: rs[r['arm']]=r
        rs=[r for r in rs.values() if r['status']=='done' and not r.get('flags') and
            not re.search(r'smoke|preflight|quick|receipt|(^|-)qual|control|check',r['arm'] or '',re.I)]
        selected=[r for r in rs if not q.get('arm') or q['arm'] in r['arm']]
        value=None;unit='unqualified';method='pending source-unit audit';evidence=[];details={};qualified=False
        if m=='label_agreement' and node in POOLED_LABEL and node in by:
            z=by[node];value=z['strict_matches']/z['cells'];unit='eligible dynamical cells (strict)'
            evidence=[r['id'] for r in rs];method='sum audited counts; unresolved cells are misses'
            details={'numerator':z['strict_matches'],'denominator':z['cells']}
            qualified=st=='done'
            if not qualified: method+='; partial coverage, final verdict pending'
        elif m=='label_agreement' and node in ('n08','n08d') and selected:
            vals=[(r['id'],r['metrics'].get(m)) for r in selected]
            if all(v in (0,1) and not r['metrics'].get('cells') for r,(_,v) in zip(selected,vals)):
                value=sum(v for _,v in vals)/len(vals);unit='one registered trajectory cell per source run'
                evidence=[r for r,_ in vals];method='mean of binary cell labels; source name filter retained'
                details={'denominator':len(vals),'numerator':sum(v for _,v in vals)};qualified=st=='done'
        elif pid=='p10a' and (source_dir/'r1032-graph-results.csv').exists():
            with (source_dir/'r1032-graph-results.csv').open() as h: groups=list(csv.DictReader(h))
            denom=sum(float(g['votes']) for g in groups)
            value=sum(float(g['votes'])*float(g['heterogeneity_gain']) for g in groups)/denom
            unit='group vote-weighted matched-graph excess differences';evidence=['r1032']
            method='recompute weighted average from per-graph source rows; overlapping memberships retained'
            details={'groups':len(groups),'vote_memberships':denom};qualified=True
        elif pid=='p12a' and read('r0640-result.json'):
            z=read('r0640-result.json')['metrics'];value=z['n_cyclic_above_null']/z['n_units']
            unit='160 human question-turn units';evidence=['r0640'];qualified=True
            method='recompute primary count / full prompt-unit denominator; sensitivities separate'
            details={'numerator':z['n_cyclic_above_null'],'denominator':z['n_units']}
        elif pid=='p18a' and read('r3333-result.json'):
            z=read('r3333-result.json')['metrics'];value=z['sum_num_rum_l0.1_debiased']/z['sum_den']
            unit='paired within-post triangles; owner-corrected primary gain';evidence=['r3333'];qualified=True
            method='recompute corrected gain from source sufficient sums; raw maximum confounded by rater coupling'
            details={'numerator':z['sum_num_rum_l0.1_debiased'],'denominator':z['sum_den'],
                     'qualification':'uses owner corrected primary estimand; not a maximum across unrelated representations'}
        elif pid=='p13b1' and (source_dir/'n13b-original-starts.csv').exists():
            with (source_dir/'n13b-original-starts.csv').open() as h: starts=list(csv.DictReader(h))
            reuse=read('n13b-reuse.json')
            assert len({r['source_id'] for r in starts})==len(starts)
            n=len(starts)+len(reuse)
            k=sum(r['converged']=='True' for r in starts)+sum(r['label_agreement']==1 for r in reuse)
            value=k/n;unit='183 original handoff starts; strict explanation coverage'
            evidence=[r['run'] for r in starts];method='raw original-start rows plus reused observed returns; closed cycles without required continuation remain unexplained'
            details={'numerator':k,'denominator':n,'not_local_theorem_agreement':True};qualified=True
        elif pid=='p15b1' and (source_dir/'r7178-cells.csv').exists():
            with (source_dir/'r7178-cells.csv').open() as h: cells=list(csv.DictReader(h))
            n=sum(int(r['rows']) for r in cells);k=sum(int(r['agree']) for r in cells)
            assert len({r['run'] for r in cells})==len(cells)
            value=k/n;unit='79404 algorithm/step settings, unresolved as misses';evidence=['r7178']
            method='sum exact per-setting counts from all 1884 source rows; not unequal-arm median'
            details={'numerator':k,'denominator':n,'source_runs':[r['run'] for r in cells]};qualified=True
        elif pid=='p16b1' and read('r7166-summary.json'):
            z=read('r7166-summary.json');value=z['agree']/z['n'];unit='eligible small-start dynamical cells'
            evidence=['r6086','r6572','r7166'];method='independent joined-cell reader; original resolved rows retained'
            details=z;qualified=True
        elif node=='n16' and pid in ('p16a','p16b') and read('r6087-review.json'):
            low='share_no_condorcet' if pid=='p16a' else 'share_no_condorcet_single_order'
            value,groups=judge_bounds(read('r6087-review.json'),low,low+'_upper_bound')
            unit='median of eight judge prevalences; 360 sampled prompts each'
            evidence=['r6087','r6923'];method='recompute judge identification bounds from all dataset counts'
            details={'judges':groups,'missing_is_unknown':True};qualified=True
        elif pid in registry:
            a=registry[pid];z=read(a['file'])
            if z:
                for k in a['keys']:
                    z=z.get(k) if isinstance(z,dict) else None
                value=z;unit=a['unit'];evidence=a['runs'];method=a['method'];qualified=a.get('qualified',True)
        elif (m in EXTREMA or (pid=='p12b1' and q.get('agg')=='max')) and selected:
            vals=[(r['id'],r['metrics'].get(m)) for r in selected if isinstance(r['metrics'].get(m),(float,int))]
            vals=[(r,v) for r,v in vals if math.isfinite(v)]
            if vals:
                value=max(v for _,v in vals) if q.get('agg')=='max' else min(v for _,v in vals)
                unit='cell extrema/count threshold' if not m.startswith('sections_') else 'report sections'
                evidence=[r for r,_ in vals];method='associative extremum; no unequal-arm median'
                # Zero violation claims need all inputs; positive counterexamples are sufficient now.
                qualified=st=='done' or (q['op']=='<=' and value>q['value']) or m.startswith('sections_')
        # Program-owned corrections take precedence over this assembly's older reductions.
        from program_scores94 import corrected
        official = corrected(last, q, source_dir)
        if official is not None:
            value=official['value'];qualified=official['qualified'];unit=official['unit']
            evidence=official['evidence'];method=official['method'];details=official['details']
        new=verdict(value,q) if qualified else 'pending'
        if official is not None and qualified:
            assert (new=='held') == details['program_held'], 'program verdict does not match registered threshold'
        oldver=('held' if first.get('held') else 'failed') if first.get('held') is not None else 'pending'
        recentver=('held' if last.get('held') else 'failed') if last.get('held') is not None else 'pending'
        reason=None
        if new=='pending':
            if not rs and st in (None,'pending'):reason='branch not run; no observation'
            elif not qualified and value is not None:reason='partial source coverage; completed subset only'
            else:reason='raw cell/prompt/matrix aggregation or frozen scope still required; arm median invalid'
        if not rs and not any(r['node']==node for r in rows) and st in (None,'pending') and not qualified:
            new='not run';reason='branch not run; no observation'
        results.append(dict(node=node,id=pid,claim=f"{m} {q['op']} {q['value']}",p=q.get('p'),
            measured=value,verdict=new,unit=unit,method=method,evidence_runs=evidence,runs=(f'{evidence[0]} … {evidence[-1]} ({len(evidence)} sources; exact IDs in audit JSON)' if len(evidence)>4 else ', '.join(evidence)) or 'none',
            node_status=st,old_measured=first.get('measured'),old_verdict=oldver,
            prior_latest_measured=last.get('measured'),prior_latest_verdict=recentver,
            transition=f'{oldver} -> {new}',changed_verdict=oldver!=new,details=details,pending_reason=reason,
            correction_needed=new!='pending' and (last.get('measured')!=value or recentver!=new)))
    return results


def markdown(rows):
    lines=['### Scoring-unit audit (20:25 ruling)',
           'Derived from archived source counts and independent raw-cell readers. No production-arm median is used. '
           'An unqualified legacy verdict is suspended to pending; this is a bookkeeping correction, not contrary scientific evidence. '
           'Reader-derived numbers retain their reader run IDs. The full raw-result rescore remains incomplete until every active source is qualified.',
           '| node / prediction | unit | old → new | measured | source runs / remaining work |',
           '|---|---|---|---|---|']
    for r in rows:
        v=r['measured'];v=f'{v:.10g}' if isinstance(v,(float,int)) else str(v)
        ev=', '.join(r['evidence_runs'])
        if len(ev)>240: ev=f"{r['evidence_runs'][0]} … {r['evidence_runs'][-1]} ({len(r['evidence_runs'])}; exact IDs in JSON)"
        lines.append(f"| {r['node']} / {r['id']} | {r['unit']} | {r['transition']} | {v} | {ev or r['pending_reason']} |")
    return '\n\n'.join(lines[:2])+'\n\n'+'\n'.join(lines[2:])+'\n'
