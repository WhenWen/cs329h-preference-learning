"""R7 loaders: pinned, ungated Hugging Face sources -> long pairwise vote tables.

Every table has columns a, b (item names), y (1 = a preferred, 0.5 = tie,
0 = b preferred), cluster (bootstrap resampling unit) plus grouping columns.
Response text is only hashed (to identify summaries within a post); no text is
persisted.
"""
import hashlib
import json
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

# Pinned revisions, checked 2026-11-28 via the HF API (all three: gated=False).
SOURCES = {
    # summarize_from_feedback ships a loading script; its auto-converted parquet
    # branch (refs/convert/parquet) is pinned by commit.
    'summarize': ('openai/summarize_from_feedback', 'a4d82a1068e43c8edee69c452a7e763722bd5496'),
    'multipref': ('allenai/multipref', '12910233a0238a997ebe425656e9dfed7b0ff031'),
    'prism': ('HannahRoseKirk/prism-alignment', '18ab5cfb37456f4ec8cbc00212ce54cf7b1239f6'),
}
AXIS_CRITERIA = ['accuracy', 'coverage', 'coherence']
MP_ASPECTS = ['helpful', 'truthful', 'harmless']
MP_PREF = {'A-is-clearly-better': 1.0, 'A-is-slightly-better': 1.0, 'Tie': .5,
           'B-is-slightly-better': 0.0, 'B-is-clearly-better': 0.0}


def fetch(key, filename):
    repo, revision = SOURCES[key]
    return hf_hub_download(repo, filename, repo_type='dataset', revision=revision)


def h(text):
    return hashlib.sha1((text or '').encode('utf-8')).hexdigest()[:16]


def context_id(info):
    """Use a stable prompt key even when the source's post id is absent."""
    value=info.get('id')
    if value is not None and not pd.isna(value) and str(value).strip():
        return 'id:' + str(value)
    text=info.get('article') or info.get('post')
    if isinstance(text,str) and text.strip():
        return 'text:' + hashlib.sha256(text.encode('utf-8')).hexdigest()
    raise ValueError('Missing context id and prompt text')


def summarize_comparisons():
    rows = []
    for split in ['train', 'validation']:
        t = pd.read_parquet(fetch('summarize', f'comparisons/{split}/0000.parquet'))
        for info, summ, choice, worker, batch, extra in zip(t['info'], t['summaries'], t['choice'],
                                                            t['worker'], t['batch'], t['extra']):
            s0, s1 = summ[0], summ[1]
            if choice not in (0, 1):
                raise ValueError(f'Unexpected choice {choice}')
            conf = None if extra is None else extra.get('confidence')
            source = 'tldr' if info.get('subreddit') else ('cnndm' if info.get('site') or info.get('article') else 'other')
            rows.append((context_id(info), s0['policy'], s1['policy'], h(s0['text']), h(s1['text']),
                         1.0 if choice == 0 else 0.0, worker, batch, split,
                         np.nan if conf is None else float(conf), source))
    df = pd.DataFrame(rows, columns=['post', 'a', 'b', 'ta', 'tb', 'y', 'worker', 'batch',
                                     'hf_split', 'confidence', 'source'])
    df['cluster'] = df['post']
    return df


def summarize_axis_ratings():
    rows = []
    for split in ['test', 'validation']:
        t = pd.read_parquet(fetch('summarize', f'axis/{split}/0000.parquet'))
        for info, s, worker, batch in zip(t['info'], t['summary'], t['worker'], t['batch']):
            axes = s['axes'] or {}
            rows.append({'post': context_id(info), 'policy': s['policy'], 'th': h(s['text']),
                         'worker': worker, 'batch': batch, 'hf_split': split,
                         **{c: axes.get(c) for c in ['overall'] + AXIS_CRITERIA}})
    return pd.DataFrame(rows)


def summarize_axis_votes(ratings=None):
    """Pairs of distinct summaries rated by the same worker on the same post,
    one row per criterion (Likert comparison, equal scores = tie)."""
    r = summarize_axis_ratings() if ratings is None else ratings
    out = []
    for (post, worker), g in r.groupby(['post', 'worker'], sort=False):
        g = g.drop_duplicates('th')
        if len(g) < 2:
            continue
        recs = g.to_dict('records')
        for x in range(len(recs)):
            for z in range(x + 1, len(recs)):
                u, v = recs[x], recs[z]
                for c in ['overall'] + AXIS_CRITERIA:
                    if u[c] is None or v[c] is None or pd.isna(u[c]) or pd.isna(v[c]):
                        continue
                    y = 1.0 if u[c] > v[c] else (0.0 if u[c] < v[c] else .5)
                    out.append((post, worker, u['batch'], u['policy'], v['policy'], u['th'], v['th'], c, y))
    df = pd.DataFrame(out, columns=['post', 'worker', 'batch', 'a', 'b', 'ta', 'tb', 'criterion', 'y'])
    df['cluster'] = df['post']
    return df


def multipref_votes():
    t = pd.read_parquet(fetch('multipref', 'data/train-00000-of-00001.parquet'))
    out = []; unknown = 0; total = 0
    for row in t.itertuples(index=False):
        for pool, annotations in [('crowd', row.normal_worker_annotations),
                                  ('expert', row.expert_worker_annotations)]:
            if annotations is None:
                continue
            for k, ann in enumerate(annotations):
                for aspect in ['overall'] + MP_ASPECTS:
                    pref = ann.get(f'{aspect}_pref')
                    total += 1
                    if pref not in MP_PREF:
                        unknown += 1; continue
                    out.append((row.comparison_id, row.prompt_id, row.model_a, row.model_b, pool,
                                ann.get('evaluator'), aspect, MP_PREF[pref],
                                ann.get(f'{aspect}_confidence'), row.subject_study, row.category,
                                row.source))
    if total == 0 or unknown > .01 * total:
        raise RuntimeError(f'MultiPref preference labels unrecognized: {unknown}/{total}')
    df = pd.DataFrame(out, columns=['comparison', 'prompt', 'a', 'b', 'pool', 'evaluator', 'aspect',
                                    'y', 'confidence', 'subject', 'category', 'source'])
    df['cluster'] = df['comparison']
    df.attrs['unknown_labels'] = unknown
    return df


PRISM_GROUPS = {
    'region': ('location', 'special_region'), 'locale': ('study_locale', None),
    'gender': ('gender', None), 'age': ('age', None),
    'religion': ('religion', 'simplified'), 'ethnicity': ('ethnicity', 'simplified'),
    'english': ('english_proficiency', None), 'familiarity': ('lm_familiarity', None),
    'education': ('education', None),
}


def prism_votes():
    u = pd.read_json(fetch('prism', 'utterances.jsonl'), lines=True)
    u = u[['interaction_id', 'conversation_id', 'user_id', 'turn', 'within_turn_id', 'model_name', 'score']]
    u = u.dropna(subset=['score'])
    m = u.merge(u, on=['interaction_id', 'conversation_id', 'user_id', 'turn'], suffixes=('_a', '_b'))
    m = m[(m.within_turn_id_a < m.within_turn_id_b) & (m.model_name_a != m.model_name_b)]
    y = np.where(m.score_a > m.score_b, 1.0, np.where(m.score_a < m.score_b, 0.0, .5))
    df = pd.DataFrame({'conversation': m.conversation_id.to_numpy(), 'user': m.user_id.to_numpy(),
                       'turn': m.turn.to_numpy(), 'a': m.model_name_a.to_numpy(),
                       'b': m.model_name_b.to_numpy(), 'y': y})
    survey = [json.loads(line) for line in open(fetch('prism', 'survey.jsonl'))]
    demo = {}
    for s in survey:
        rec = {}
        for name, (field, sub) in PRISM_GROUPS.items():
            v = s.get(field)
            if sub is not None:
                v = v.get(sub) if isinstance(v, dict) else None
            rec[name] = v if isinstance(v, str) and v.strip() else None
        demo[s['user_id']] = rec
    for name in PRISM_GROUPS:
        df[name] = [demo.get(x, {}).get(name) for x in df['user']]
    df['cluster'] = df['user']
    return df
