"""CPU reporting of separate ordinary and cross-fitted curl estimands."""
import json

def report(source, rows, out):
    def read(run):
        p=source/(run+'-result.json')
        return json.loads(p.read_text()).get('metrics',{}) if p.exists() else {}
    arena=read('r7070');rapid=read('r7161')
    log=source/'r7070-stdout.log'
    if log.exists():
        for line in log.read_text().splitlines():
            if line.startswith(('half {','drop {')):
                tie,body=line.split(' ',1)
                for key,value in json.loads(body).items(): arena[key+'_'+tie]=value
    table=[]
    for tie in ['half','drop']:
        table.append(dict(dataset='Arena',run='r7070',scope='51 models / 930 pairs',ties=tie,
            kappa_minus_binary_null=arena.get('kappa_excess_'+tie),
            cross_share=arena.get('cross_share_'+tie),cross_minus_null=arena.get('cross_excess_'+tie),
            tie_aware_null_excess=None,qualification='tie-preserving null and outer data uncertainty pending'))
    for c in ['style','coherence','alignment']:
        table.append(dict(dataset='Rapidata '+c,run='r7161',scope='282 prompts; model level',ties='binary recorded preferences',
            kappa_minus_binary_null=rapid.get(c+'_model_kappa_excess'),
            cross_share=rapid.get(c+'_model_cross_curl_share'),cross_null=rapid.get(c+'_model_cross_curl_share_null'),
            image_cross_share=rapid.get(c+'_image_cross_curl_share'),
            qualification='matched-vote subset; audit observation dependence and population uncertainty'))
    # Show absence beside every stored cyclic-share result instead of silently treating binary null as tie-aware.
    for r in rows:
        if r['node'] not in ['n09','n09b','n12','n12b','n18','n18b','n19','n19b'] or r['status']!='done' or r.get('flags'):continue
        if any(x in (r['arm'] or '') for x in ['control','smoke','check','quick']):continue
        m=r.get('metrics') or {}
        ks={k:v for k,v in m.items() if 'kappa' in k or 'cross' in k or 'split_curl' in k}
        if ks:table.append(dict(dataset=r['node'],run=r['id'],scope=r['arm'],raw_fields=ks,
            cross_fitted_curl=m.get('cross_share',None),tie_aware_null=m.get('tie_aware_kappa_excess',None),
            ties_dropped=m.get('kappa_excess_drop',None),qualification='not interchangeable: missing fields mean pending, not zero'))
    (out/'n93-realdata-curl.json').write_text(json.dumps(table,indent=1))
    f=lambda x:'pending' if x is None else f'{x:.6g}'
    md=['### Real-data curl: required qualifications and corrections',
        '**Retractions:** the rev-36 assertion that Arena excess vanishes under cross-fitting is retracted: its negative value was ordinary kappa minus a binary null with half-credit ties. The rev-36 Rapidata per-prompt cycle assertion and the later near-zero r6925 model-level result cannot be retained as qualified conclusions. r7161 repairs one-sided vote matching and supplies new positive cross-products, shown below; these do not by themselves establish majority cycles or a population effect.',
        '**Derived:** half-credit outcome variance is p(1-p)-t/4, where t is tie probability. A binary null adds t/4 vote variance. Cross-products of independent split errors remove their noise expectation; repeated splits of the same data are not independent datasets. Split-to-split SD is not a sampling SE. Correlated raters/prompts and nonlinear-logit bias still need qualification.',
        '| source / scope | tie treatment | kappa minus binary BT null | cross-fitted curl | cross-fitted null or excess |',
        '|---|---|---|---|---|']
    for r in table[:5]:
        last=('excess '+f(r.get('cross_minus_null'))) if r['run']=='r7070' else ('null '+f(r.get('cross_null'))+'; image curl '+f(r.get('image_cross_share')))
        md.append(f"| {r['dataset']} / {r['run']} / {r['scope']} | {r['ties']} | {f(r.get('kappa_minus_binary_null'))} | {f(r.get('cross_share'))} | {last} |")
    md+=['| MT-Bench / R4 | half-credit; ties-dropped | original owner results below | pending matched split-half calculation | tie-aware null pending |',
         '| Human annotators / R7 | dataset-specific | original owner results below | pending matched split-half calculation | tie-aware / ties-dropped comparison pending |',
         'The Arena r7070 graph differs from the original r0536 36-model clique, so its values cannot replace that graph\'s statistic. All existing real-data cyclic fields, alongside explicit missing cross-fit/tie qualifications, are in `n93-realdata-curl.json`. Tie-preserving nulls for half-credit data are still missing; this reporting requirement is unfinished. Binary Rapidata votes have t=0 only if ties truly are absent from their observation protocol. No tie-aware value is invented.',
         'Sources archived with this pass: `rescore_sources/j0279-tie-null.md`, `rescore_sources/j0243-crossfit.md`, r7070 and r7161 result files. The proposer\'s positive population interpretation is provisional; the measured quantities above are retained separately.']
    return '\n\n'.join(md[:3])+'\n\n'+'\n'.join(md[3:])+'\n'
