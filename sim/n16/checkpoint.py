"""Small durable item checkpoints in the arm's existing store."""
import json, os

def _ensure_local_parent(fs,path):
    protocols=(fs.protocol,) if isinstance(fs.protocol,str) else fs.protocol
    if 'file' in protocols or 'local' in protocols:
        fs.makedirs(path.rsplit('/',1)[0],exist_ok=True)


def open_store(identity):
    import fsspec
    prefix=os.environ.get('LOOP_GCS_DIR')
    if not prefix:raise RuntimeError('LOOP_GCS_DIR required for durable progress')
    fs,path=fsspec.core.url_to_fs(prefix.rstrip('/')+'/keep/n16/checkpoint.json')
    payload={'identity':identity,'records':[],'exclusions':[]}
    if fs.exists(path):
        with fs.open(path,'r') as f:payload=json.load(f)
        if payload['identity']!=identity:raise ValueError('Checkpoint identity mismatch; fresh arm required')
    def save(records,exclusions):
        # Single writer per arm; file is tiny and object-store writes are atomic.
        _ensure_local_parent(fs,path)
        with fs.open(path,'w') as f:json.dump({'identity':identity,'records':records,'exclusions':exclusions},f)
    return payload,save


def open_raw_store(identity):
    """Retain the latest fully scored item before any fallible analysis."""
    import fsspec
    prefix=os.environ.get('LOOP_GCS_DIR')
    if not prefix:raise RuntimeError('LOOP_GCS_DIR required for raw score checkpoint')
    fs,path=fsspec.core.url_to_fs(prefix.rstrip('/')+'/keep/n16/raw_pairs.json')
    payload=None
    if fs.exists(path):
        with fs.open(path,'r') as f:payload=json.load(f)
        if payload['identity']!=identity:raise ValueError('Raw checkpoint identity mismatch')
    def save(item_id,pairs):
        _ensure_local_parent(fs,path)
        with fs.open(path,'w') as f:json.dump({'identity':identity,'item_id':item_id,'pairs':pairs},f)
    return payload,save
