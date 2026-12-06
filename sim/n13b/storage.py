"""Small durable artifacts in the arm store; no implicit missing-data fallback."""
import json
import os
from pathlib import Path
import numpy as np


def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    if isinstance(x,np.bool_):return bool(x)
    return x

class Store:
    def __init__(self):
        self.root=Path(os.environ['LOOP_RUN_DIR']); self.root.mkdir(exist_ok=True,parents=True)
        self.run=os.environ.get('LOOP_RUN_ID','check')
        self.bucket=None;uri=os.environ.get('LOOP_GCS_DIR','')
        if uri:
            assert uri.startswith('gs://'), 'Use CPU GCS pool'
            from google.cloud import storage
            name,self.prefix=uri[5:].split('/',1); self.bucket=storage.Client().bucket(name)
    def put(self,path):
        if self.bucket:self.bucket.blob(self.prefix.rstrip('/')+'/keep/'+str(path.relative_to(self.root))).upload_from_filename(str(path))
    def json(self,path,payload):
        path=self.root/path;path.parent.mkdir(exist_ok=True,parents=True)
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(clean(payload),allow_nan=False,indent=2));tmp.replace(path);self.put(path)
        return path
    def progress(self,fraction,metrics):
        path=self.root/'progress.jsonl'
        with path.open('a') as f:f.write(json.dumps(clean(dict(fraction=fraction,metrics=metrics)),allow_nan=False)+'\n')
        self.put(path)
    def restore(self):
        if not self.bucket:return
        prefix=self.prefix.rstrip('/')+'/keep/checkpoints/'
        for b in self.bucket.list_blobs(prefix=prefix):
            p=self.root/'checkpoints'/b.name[len(prefix):];p.parent.mkdir(exist_ok=True,parents=True);b.download_to_filename(str(p))


def source_blob(uri,key):
    from google.cloud import storage
    name,prefix=uri[5:].split('/',1)
    return storage.Client().bucket(name).blob(prefix.rstrip('/')+'/keep/'+key)
