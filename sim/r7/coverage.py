"""Read-only dataset qualification on CPU hosts."""
import json
import os
from pathlib import Path
from . import data as D

def main():
    out=Path(os.environ['LOOP_RUN_DIR']); rows=[]
    for name,load,who,context in [('summarize',D.summarize_comparisons,'worker','post'),
            ('axis',D.summarize_axis_votes,'worker','post'),
            ('multipref',D.multipref_votes,'evaluator','prompt'),
            ('prism',D.prism_votes,'user','conversation')]:
        df=load()
        if name=='axis': df=df[df.criterion=='overall']
        if name=='multipref': df=df[df.aspect=='overall']
        row={'dataset':name,'rows':len(df),'annotators':int(df[who].nunique()),
             'contexts':int(df[context].nunique()),'missing_ids':int(df[who].isna().sum()),
             'columns':list(df.columns),'per_annotator_counts':df.groupby(who).size().describe().to_dict()}
        if name in ('summarize','axis'):
            key=df.post.astype(str)+':'+df[['ta','tb']].apply(lambda r:'|'.join(sorted(r)),axis=1)
            row['identical_comparisons_with_multiple_workers']=int(df.assign(key=key).groupby('key')[who].nunique().gt(1).sum())
        elif name=='multipref':
            row['identical_comparisons_with_multiple_workers']=int(df.groupby('comparison')[who].nunique().gt(1).sum())
        rows.append(row)
        (out/'progress.jsonl').open('a').write(json.dumps({'fraction':len(rows)/4,'metrics':row})+'\n')
        print(json.dumps(row),flush=True)
    (out/'coverage.json').write_text(json.dumps(rows,indent=2))
    (out/'result.json').write_text(json.dumps({'metrics':{'qualified_datasets':len(rows)},'state':{},'cost':0,'tracking_url':None}))
if __name__=='__main__': main()
