"""End-to-end regression for pooled reader denominators and result serialization."""
import gzip,hashlib,json,os,sys,tempfile,time
from pathlib import Path
from sim.n23 import fate

def main():
    started=time.monotonic();output=Path(os.environ['LOOP_RUN_DIR']).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);(tmp/'sim/n23/data').mkdir(parents=True)
        with gzip.open(tmp/'sim/n23/data/production.json.gz','wt') as f:
            json.dump({'matrices':[{'sources':['n16b'],'matrix_sha256':'fixture'}]},f)
        rows=[dict(matrix=0,cell_key=str(i),start='small' if i<450 else 'large',resolved=i<4,agree=i<3) for i in range(900)]
        rows[6].update(label='pending_parent',rank=0,alpha=1.)
        raw=('\n'.join(json.dumps(r) for r in rows)+'\n').encode();sha=hashlib.sha256(raw).hexdigest()
        extensions=[dict(rows[i],resolved=i==4,agree=i==4,parent_run='original',parent_cells_sha256=sha,matrix_sha256='fixture') for i in (4,5)]
        ext=('\n'.join(json.dumps(r) for r in extensions)+'\n').encode()
        (tmp/'sources.json').write_text(json.dumps(dict(originals=[dict(run='original',store='original')],extensions=[dict(run='extension',store='extension')],excluded=[dict(run='failed',status='failed')],mixture_parent=dict(run='parent',store='parent',files=['cells.jsonl']))))
        parent=json.dumps(dict(rank=0,tau_index=8,alpha_index=8,start='small',t_end=1e7,l1m_1e07=1e-9)).encode()
        fate.fetch=lambda uri: raw if uri.startswith('original/') else parent if uri.startswith('parent/') else ext
        os.chdir(tmp);os.environ['LOOP_RUN_DIR']=str(tmp/'out');sys.argv=['fate','--sources','sources.json']
        if '--final' in sys.orig_argv:sys.argv.append('--final')
        fate.main()
        result=json.loads((tmp/'out/result.json').read_text());m=result['metrics']
        assert m['extension_cells']==2
        if '--final' in sys.argv:
            assert m['reserved_parent_joined']==1
            assert m['cells_small']==450 and m['resolved_small']==5
            assert m['pooled_resolved_only_agreement']==4/5 and m['label_agreement']==4/450
            assert m['unresolved_small']==445 and m['resolved_disagreements_small']==1
        import csv
        g=next(r for r in csv.DictReader((tmp/'out/extension-agreement.csv').open()) if r['source']=='pooled' and r['start']=='small')
        assert int(g['original_cells'])==450 and int(g['updated_unresolved'])==445
        assert float(g['updated_resolved_only'])==.8
    output.mkdir(parents=True,exist_ok=True)
    (output/'result.json').write_text(json.dumps(dict(metrics=dict(control_pass=1,checks=7),state={},cost=(time.monotonic()-started)/3600,tracking_url='')))
if __name__=='__main__':main()
