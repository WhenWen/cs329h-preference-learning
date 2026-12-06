"""Remote-only numerical qualification; failure never emits a successful result."""
import json
import os
from pathlib import Path
import time
import unittest
import test_core
import test_identity
import test_grid

start = time.monotonic()
out = Path(os.environ['LOOP_RUN_DIR'])
out.mkdir(parents=True,exist_ok=True)
(out/'progress.jsonl').write_text(json.dumps({'fraction':0,'metrics':{}})+'\n')
try:
    from pypdf import PdfReader
    print('\n'.join(p.extract_text() for p in PdfReader('paper/preanalysis-graded.pdf').pages),flush=True)
except ImportError:
    print('PDF reader unavailable; see separate source-reading step.',flush=True)
suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in [test_core,test_identity,test_grid])
result = unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful():
    raise SystemExit(1)
metrics = {'control_pass':1,'tests_passed':result.testsRun,'bt_window_cells':0,'probit_window_cells':0,'label_agreement':None}
(out/'progress.jsonl').write_text(json.dumps({'fraction':1,'metrics':metrics})+'\n')
(out/'result.json').write_text(json.dumps({'metrics':metrics,'state':{'scope':'numerical qualification only; no grid label metric'},'cost':0.,'cpu_chip_hours':(time.monotonic()-start)/3600,'tracking_url':None}))
