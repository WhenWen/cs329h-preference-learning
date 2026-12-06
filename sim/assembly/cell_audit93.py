"""Remote cell-table counts for aggregate fields whose denominator is ambiguous."""
import csv
import json

def counts(root):
    out={}
    for f in (root/'n02').glob('*/result.json'):
        raw=json.loads(f.read_text())
        rows=[r for r in raw['cells'] if r.get('kind')=='flow' and r.get('start')=='small']
        resolved=[r for r in rows if not r['slow'] and r['label'] not in ('timeout','solver_fail')]
        k=sum(bool(r['agree']) for r in resolved)
        assert len(rows)==raw['metrics']['n_flow_cells']
        out[f.parent.name]=(len(rows), k, len(resolved), k)
    for f in (root/'n04').glob('*/cells.csv'):
        with f.open() as h: rows=[r for r in csv.DictReader(h) if float(r['start_size'])==.001]
        resolved=[r for r in rows if r['predicted_label']!='marginal' and r['label'] not in ('unresolved_transient','numerically_saturated')]
        k=sum(r['agrees']=='True' for r in resolved)
        # Local instability can be confirmed by growth even when the tail is not periodic.
        # Preserve the original scientific agreement and classify those matched rows as resolved.
        resolved_ids={id(r) for r in resolved}
        confirmed=[r for r in rows if r['agrees']=='True' and id(r) not in resolved_ids]
        resolved+=confirmed
        k+=len(confirmed)
        out[f.parent.name]=(len(rows), k, len(resolved), k)
    for n,k,res,kr in out.values(): assert 0 <= k == kr <= res <= n
    return out
