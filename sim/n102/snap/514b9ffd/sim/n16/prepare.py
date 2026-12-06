"""Freeze source data on a compute host; never run experiments on the gateway."""
import collections, csv, hashlib, io, json, os, time, urllib.request
from pathlib import Path
import pyarrow.parquet as pq

MT='f7d2896d2cc5d80f8b55c2bbc722613555233c25'
AE='2edc6fad8be6b14ea7230aabfd08188da6b8b814'
SOURCES=[]
def fetch(url):
    with urllib.request.urlopen(url,timeout=180) as r: data=r.read()
    SOURCES.append({'url':url,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    return data

def outcome(row):
    w=row['winner']
    if w in ('model_a','A'): return 1.
    if w in ('model_b','B'): return 0.
    if w in ('tie','tie (bothbad)','tie (both bad)','tie (inconsistent)'): return .5
    raise ValueError(f'unknown winner {w!r}')

def transcript(conv,turn):
    # Some rows already contain only the evaluated prefix, others both turns.
    selected=[]; assistants=0
    for x in conv:
        selected.append({'role':x['role'],'content':x['content']})
        if x['role']=='assistant':
            assistants+=1
            if assistants==turn:break
    if assistants!=turn:raise ValueError('Incomplete evaluated conversation')
    return selected

def mt_items():
    root=f'https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/{MT}/data/'
    human=pq.read_table(io.BytesIO(fetch(root+'human-00000-of-00001-25f4910818759289.parquet'))).to_pylist()
    gpt=pq.read_table(io.BytesIO(fetch(root+'gpt4_pair-00000-of-00001-c0b431264a82ddc0.parquet'))).to_pylist()
    assert len(human)==3355 and len(gpt)==2400
    print('SOURCE_EXAMPLE',json.dumps({k:human[0][k] for k in ('question_id','turn','model_a','model_b','winner','judge')}),flush=True)
    answers={}; users={}; votes=collections.defaultdict(list); gvotes=collections.defaultdict(list)
    models=sorted({r[k] for r in human for k in ['model_a','model_b']});assert len(models)==6
    for source,rows in [('human',human),('gpt4',gpt)]:
        for r in rows:
            q,t=int(r['question_id']),int(r['turn']); a,b=r['model_a'],r['model_b']
            for suffix,model in [('a',a),('b',b)]:
                conv=transcript(r['conversation_'+suffix],t)
                key=(q,t,model)
                if key in answers:assert answers[key]==conv, f'Conflicting response {key}'
                answers[key]=conv
                us=[m['content'] for m in conv if m['role']=='user']
                if (q,t) in users: assert users[q,t]==us
                users[q,t]=us
            i,j=sorted([models.index(a),models.index(b)])
            y=outcome(r); y=y if models.index(a)==i else 1-y
            (votes if source=='human' else gvotes)[q,t,i,j].append(y)
    items=[]
    allagree=[]; decisive=[]; majority_agree=[]
    for q in range(81,161):
        for t in (1,2):
            rows=[]
            for i in range(6):
                for j in range(i+1,6):
                    ys=votes.get((q,t,i,j),[]); gs=gvotes[q,t,i,j]
                    assert gs
                    gy=sum(gs)/len(gs); glabel=.5 if gy==.5 else float(gy>.5)
                    if ys:
                        ym=sum(ys)/len(ys); ylabel=.5 if ym==.5 else float(ym>.5)
                        rows.append({'i':i,'j':j,'n':len(ys),'win_sum':sum(ys),'majority':ylabel,'gpt4_label':glabel})
                        majority_agree.append(float(ylabel==glabel))
                        allagree.extend(float(y==glabel) for y in ys)
                        decisive.extend(float(y==glabel) for y in ys if y!=.5 and glabel!=.5)
            items.append({'id':f'mt-{q}-{t}','dataset':'mt','question_id':q,'turn':t,'models':models,
                          'instruction':'\n'.join(users[q,t]),'responses':['\n\n'.join(m['role'].upper()+': '+m['content'] for m in answers[q,t,model]) for model in models],
                          'human_votes':rows})
    metrics={'mt_items':len(items),'source_human_rows':len(human),'source_gpt4_rows':len(gpt),'gpt4_inconsistent_rows':sum(r['winner']=='tie (inconsistent)' for r in gpt),
             'gpt4_human_vote_agreement_with_ties':sum(allagree)/len(allagree),
             'gpt4_human_vote_agreement_decisive':sum(decisive)/len(decisive),
             'gpt4_human_majority_agreement_with_ties':sum(majority_agree)/len(majority_agree)}
    return items,metrics

def alpaca_items():
    rows=json.loads(fetch(f'https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/{AE}/alpaca_eval_all_outputs.json'))
    # Freeze a GitHub revision before downloading the legacy GPT-4 leaderboard.
    sha=json.loads(fetch('https://api.github.com/repos/tatsu-lab/alpaca_eval/commits/main'))['sha']
    lb=list(csv.DictReader(io.StringIO(fetch(f'https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/{sha}/src/alpaca_eval/leaderboards/data_AlpacaEval/alpaca_eval_gpt4_leaderboard.csv').decode())))
    by=collections.defaultdict(dict);strata={}
    for r in rows:
        m,ins=r['generator'],r['instruction'];strata.setdefault(ins,r.get('dataset','unspecified'))
        if ins in by[m]:assert by[m][ins]==r['output'],f'Conflicting Alpaca answer {m}'
        by[m][ins]=r['output']
    # The Hub snapshot contains only ten leaderboard models, too few within
    # any +/-10 window. The official repo stores the other frozen outputs.
    tree=json.loads(fetch(f'https://api.github.com/repos/tatsu-lab/alpaca_eval/git/trees/{sha}?recursive=1'))
    if tree.get('truncated'):raise ValueError('Truncated source file listing')
    available={r['path'].split('/')[1] for r in tree['tree'] if r['path'].startswith('results/') and r['path'].endswith('/model_outputs.json') and len(r['path'].split('/'))==3}
    eligible=sorted((float(r['win_rate']),r['']) for r in lb if r[''] in available or (r[''] in by and len(by[r['']])>=200))
    options=[]
    for i in range(len(eligible)-7):
        panel=eligible[i:i+8]
        if panel[-1][0]-panel[0][0]<=20:
            options.append((panel[-1][0]-panel[0][0],tuple(m for _,m in panel),panel))
    for _,models,panel in sorted(options):
        for m in models:
            if m not in by:
                data=json.loads(fetch(f'https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/{sha}/results/{m}/model_outputs.json'))
                for r in data:
                    ins=r['instruction'];strata.setdefault(ins,r.get('dataset','unspecified'))
                    if ins in by[m]:assert by[m][ins]==r['output']
                    by[m][ins]=r['output']
        keys=set.intersection(*(set(by[m]) for m in models))
        if len(keys)>=200:break
    else:raise ValueError(f'No complete close-quality eight-model panel: {eligible}')
    groups=collections.defaultdict(list)
    for ins in keys:groups[strata.get(ins,'unspecified')].append(ins)
    quotas={k:200*len(v)//len(keys) for k,v in groups.items()}
    remainder=200-sum(quotas.values())
    for k in sorted(groups,key=lambda k:(-(200*len(groups[k])%len(keys)),k))[:remainder]:quotas[k]+=1
    instructions=[]
    for k in sorted(groups):
        instructions.extend(sorted(groups[k],key=lambda s:hashlib.sha256(('n16-seed-0\n'+s).encode()).hexdigest())[:quotas[k]])
    assert len(instructions)==200
    items=[{'id':f'alpaca-{i:03d}','dataset':'alpaca','instruction':s,'turn':1,'models':list(models),
            'responses':[by[m][s] for m in models],'stratum':strata.get(s,'unspecified'),'human_votes':[]} for i,s in enumerate(instructions)]
    return items,{'alpaca_items':len(items),'alpaca_models':list(models),'alpaca_win_rates':dict((m,w) for w,m in panel),'alpaca_win_rate_range':panel[-1][0]-panel[0][0],'alpaca_common_instructions':len(keys),'leaderboard_revision':sha,'stratum_sample_counts':quotas}

def main():
    out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
    def progress(f,m):
        with (out/'progress.jsonl').open('a') as h:h.write(json.dumps({'fraction':f,'metrics':m})+'\n')
    progress(0,{})
    mt,mm=mt_items();progress(.4,mm)
    ae,am=alpaca_items();progress(.8,{'alpaca_items':len(ae)})
    manifest={'schema':1,'date':'2026-11-28','sources':SOURCES,'selection':am,'items':mt+ae}
    raw=json.dumps(manifest,ensure_ascii=False).encode();(out/'items.json').write_bytes(raw)
    metrics={**mm,**{k:v for k,v in am.items() if isinstance(v,(int,float))},'share_no_condorcet':None,'share_no_condorcet_single_order':None,'human_majority_agreement':mm['gpt4_human_vote_agreement_with_ties'],'manifest_complete':int(len(mt)==160 and len(ae)==200)}
    state={'manifest_sha256':hashlib.sha256(raw).hexdigest(),'selection':am,'exploitability_E0':None,'regularized_gap_Etau':None,'max_real_eigenvalue':None,'oscillation_amplitude':None,'cyclic_share_kappa':None,'note':'Source preparation, not an empirical cycle estimate'}
    (out/'result.json').write_text(json.dumps({'metrics':metrics,'state':state,'cost':0.,'tracking_url':None},indent=2));progress(1,metrics)
    print(json.dumps({'metrics':metrics,'state':state},indent=2),flush=True)
    # Read the required graded analysis plan (source document only).
    from pypdf import PdfReader
    for p in PdfReader('paper/preanalysis-graded.pdf').pages:
        print(p.extract_text())
        for ref in p.get('/Annots',[]):
            a=ref.get_object()
            if a.get('/Contents'):print('GRADER:',a['/Contents'])
if __name__=='__main__':main()
