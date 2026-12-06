"""Append exact cached human count matrices; preserve existing production indices."""
import gzip,hashlib,json,os,time
from pathlib import Path
import numpy as np
from sim.n19.rapidata import margins
from sim.n23.prepare import record
from sim.n16b import driver as d


def main():
    started=time.monotonic();out=Path(os.environ['LOOP_RUN_DIR']);out.mkdir(exist_ok=True,parents=True)
    path=Path('sim/n23/data/production.json.gz')
    with gzip.open(path,'rt') as f:manifest=json.load(f)
    matrices=manifest['matrices'];original=len(matrices);byhash={r['matrix_sha256']:r for r in matrices};sources={};rows=[];receipts=[]
    runs=dict(style='r9214',coherence='r7440',alignment='r7441')
    for view,run in runs.items():
        path=Path('sim/n23/data/rapidata')/(view+'.json');raw=path.read_bytes();src=json.loads(raw)
        counts=np.asarray(src['counts']);assert counts.shape==(len(src['prompts']),6,6)
        assert np.isfinite(counts).all() and np.all(counts>=0) and np.all(counts==np.floor(counts))
        sources[view]={p:W for p,W in zip(src['prompts'],counts)}
        receipts.append(dict(view=view,run=run,sha256=hashlib.sha256(raw).hexdigest(),prompts=len(src['prompts']),models=src['models']))
        if len(receipts)>1:assert src['models']==receipts[0]['models']
        for p,W in sources[view].items():
            _,_,sm=margins(W[None,None], 'single')
            rows.append(record('n19',view+'|'+p,sm[0],source_run=run,models=src['models'],view=view,prompt=p,
                               provenance='Exact integer counts retained by n19b; same n19 smoothing, no rounding'))
    shared=sorted(set.intersection(*(set(v) for v in sources.values())))
    for p in shared:
        W=np.stack([sources[v][p] for v in ['style','coherence','alignment']])
        _,_,sm=margins(W[None],'mixture')
        rows.append(record('n19','criteria|'+p,sm[0],source_run='r9214+r7440+r7441',models=receipts[0]['models'],view='criteria',prompt=p))
    for r in rows:
        if not r['cycle']:continue
        assert r['interior']
        h=r['matrix_sha256']
        if h in byhash:raise RuntimeError('Cross-panel duplicate needs an explicit alias join before launch')
        r.update(reuse={},sources=['n19'],aliases=[dict(source='n19',identity=r['identity'],source_run=r['source_run'])],
                 cyclic_share_kappa=float(d.core.hodge_kappa(np.array(r['P']))))
        matrices.append(r);byhash[h]=r
    manifest.update(inputs=manifest['inputs']+len(rows),unique_cyclic_matrices=len(matrices),rapidata_receipts=receipts,
                    parent_manifest_run='r16700',parent_index_prefix_preserved=original)
    with gzip.open(out/'production.json.gz','wt') as f:json.dump(d.clean(manifest),f,allow_nan=False)
    summary=dict(source_matrices=manifest['inputs'],unique_cyclic_matrices=len(matrices),original_prefix=original,
                 rapidata_matrices=len(rows),rapidata_cyclic=sum(r['cycle'] for r in rows),
                 sources={s:sum(s in r['sources'] for r in matrices) for s in ['n16b','n16c','n16g','n11','n17b','n19']},
                 numerical_grid_cells=len(matrices)*3*25*2*6,source_receipts=receipts)
    d.write(out/'manifest-summary.json',summary)
    d.write(out/'result.json',dict(metrics=dict(source_qualification_pass=1,**{k:summary[k] for k in ['source_matrices','unique_cyclic_matrices','rapidata_matrices','rapidata_cyclic']},pooled_resolved_only_agreement=None),state={},cost=(time.monotonic()-started)/3600,tracking_url=''))
    d.progress(out,1,**summary)
if __name__=='__main__':main()
