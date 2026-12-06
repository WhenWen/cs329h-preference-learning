import collections,json,os
from pathlib import Path
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from sim.n27.data import DATASET,REVISION
p=hf_hub_download(DATASET,'data/test-00000-of-00001.parquet',repo_type='dataset',revision=REVISION,token=False)
rows=pq.read_table(p).to_pylist(); counts=collections.Counter(r['subset'] for r in rows)
non=[r for r in rows if r['subset'].lower()!='ties']; ids=collections.Counter(r['id'] for r in non)
report=dict(total=len(rows),subsets=dict(counts),non_ties=len(non),unique_ids=len(ids),
            duplicate_ids=[(k,v) for k,v in ids.items() if v>1][:20],
            unique_subset_ids=len({(r['subset'],r['id']) for r in non}),
            shapes=dict(collections.Counter(str((len(r['chosen']),len(r['rejected']))) for r in non)))
print(json.dumps(report),flush=True)
out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(parents=True,exist_ok=True)
(out/'audit.json').write_text(json.dumps(report,indent=2))
(out/'result.json').write_text(json.dumps(dict(metrics=report,state={'scope':'public dataset schema audit'},cost=0.,tracking_url='')))
