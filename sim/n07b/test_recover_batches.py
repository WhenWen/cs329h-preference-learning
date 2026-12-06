import json
from pathlib import Path
import tempfile
import unittest
from sim.n07b.recover_batches import stage_rows, runtime_key

class RecoveryTests(unittest.TestCase):
    def rows(self):
        return [(f'old-B{b}.json',json.dumps({'cell_id':'cell','B':b,'replay':{'passed':b!=256}}).encode())
                for b in (256,1024,4096,16384)]
    def test_runtime_key_survives_json_but_rejects_math_changes(self):
        runtime={k:'same' for k in ('python','numpy','scipy','numba','cpu','features','environment')}
        runtime.update(llvm=(20,1,0),libc=('glibc','2.39'),blas=[{'version':'0.3.30','architecture':'Haswell','num_threads':1}])
        self.assertEqual(runtime_key(runtime),runtime_key(json.loads(json.dumps(runtime))))
        changed=json.loads(json.dumps(runtime));changed['blas'][0]['architecture']='SkylakeX'
        self.assertNotEqual(runtime_key(runtime),runtime_key(changed))

    def test_reuses_exact_bytes_and_excludes_failed_batch(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows=self.rows();got=stage_rows(rows,{('cell',256)},root,'new')
            self.assertEqual(len(got),3)
            self.assertFalse((root/'shared/results/07b/new-cell-B256.json').exists())
            for name,raw in rows[1:]:
                self.assertEqual((root/'shared/results/07b'/name.replace('old-','new-cell-')).read_bytes(),raw)
    def test_rejects_wrong_selection_and_partial_source_without_writes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with self.assertRaises(ValueError):stage_rows(self.rows(),{('cell',4096)},root,'new')
            with self.assertRaises(ValueError):stage_rows(self.rows()[:-1],{('cell',256)},root,'new')
            self.assertEqual(list(root.iterdir()),[])

if __name__=='__main__':unittest.main()
