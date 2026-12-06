"""Honor program-owned unit corrections, with immutable source verification."""
import hashlib

KINDS = {'complete_reader', 'cell_counts', 'grouped_proportions', 'pending_audit'}


def corrected(record, question, source_dir):
    spec = record.get('score_source') or {}
    if spec.get('kind') not in KINDS or record.get('suspect'):
        return None
    digest = spec.get('sha256', '')
    path = source_dir / 'program-sources' / digest
    if not digest or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Missing or changed program score source: {question['id']} {digest}")
    for key in ('metric', 'op', 'value'):
        if record.get(key) != question.get(key):
            raise ValueError(f"Program score specification differs for {question['id']}: {key}")
    prov = record.get('provenance') or {}
    value = record.get('measured')
    if value is None and record.get('measured_lower') is not None and record.get('measured_upper') is not None:
        value = [record['measured_lower'], record['measured_upper']]
    pending = spec['kind'] == 'pending_audit' or record.get('held') is None
    return dict(value=None if pending else value,
                qualified=not pending,
                unit=prov.get('unit') or spec.get('unit') or 'median across frozen judge groups and full prompt strata',
                evidence=[spec['evidence_run']],
                method='program-owned corrected score; archived source hash verified; no shard or repeated-reader median',
                details={'program_provenance': prov, 'score_source': spec,
                         'source_archive': 'program-sources/' + digest,
                         'correction_reason': record.get('correction_reason'),
                         'program_held': record.get('held')})
