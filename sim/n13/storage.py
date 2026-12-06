"""Durable checkpoints and artifacts on the CPU pool's GCS store.

The host only copies result/progress/log files automatically. Explicitly store all
scientific evidence under keep/ so both preemption and post-run cleanup are safe.
"""
import json
import os
from pathlib import Path
from google.cloud import storage


class Store:
    def __init__(self,key):
        uri=os.environ['LOOP_GCS_DIR'].rstrip('/')
        if not uri.startswith('gs://'):
            raise ValueError('N13 arms require the Google CPU pool and a gs:// store')
        bucket,_,prefix=uri[5:].partition('/')
        self.client=storage.Client()
        self.bucket=self.client.bucket(bucket)
        self.prefix=prefix
        self.checkpoint=f'{prefix}/keep/n13/checkpoint-v2/{key}'
        self.uri=uri

    def restore(self):
        entries=[]
        for blob in self.client.list_blobs(self.bucket,prefix=self.checkpoint+'/'):
            if blob.name.endswith('.json'):
                entries.append(json.loads(blob.download_as_text()))
        return entries

    def save_task(self,row,samples):
        name=f"{self.checkpoint}/{row['alpha_id']}-{row['start_id']}.json"
        self.bucket.blob(name).upload_from_string(json.dumps(dict(row=row,samples=samples),allow_nan=False),
                                                content_type='application/json')

    def upload_tree(self,root):
        root=Path(root)
        for path in sorted(root.rglob('*')):
            if path.is_file():
                self.bucket.blob(f'{self.prefix}/keep/{path.relative_to(root)}').upload_from_filename(str(path))
        return self.uri+'/keep/'
