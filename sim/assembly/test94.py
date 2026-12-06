"""Run only on compute hosts; regression cases for the n94 assembly contract."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from rescore93 import audit

def main():
    q=dict(node='n01',id='p01c',metric='label_agreement',op='>=',value=.95,p=.75)
    campaign={'by_node':[dict(node='n01',strict_matches=90,cells=100)]}
    source={'kind':'complete_reader','path':'original.json','sha256':'unused',
            'evidence_run':'r3279','unit':'5625 F1 small-start cells'}
    record=dict(q,held=True,measured=1.,provenance={'unit':source['unit']},score_source=source)
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)
        # Fixture copies the real source format; source bytes are verified on the host.
        import hashlib
        payload=b'{"run":"r3279","complete":true,"n":5625,"value":1.0}'
        source['sha256']=hashlib.sha256(payload).hexdigest()
        (dest/'program-sources').mkdir()
        (dest/'program-sources'/source['sha256']).write_bytes(payload)
        rows=audit([q],[],{'n01':{'status':'done'}},campaign,[record],dest)
        assert rows[0]['measured']==1., 'corrected complete reader must supersede shard pooling'
        assert rows[0]['evidence_runs']==['r3279']
        # A program suspension must never be silently rescored from old shards.
        pending=dict(record,held=None,measured=None,score_source=dict(source,kind='pending_audit'))
        rows=audit([q],[],{'n01':{'status':'done'}},campaign,[pending],dest)
        assert rows[0]['verdict']=='pending'
        assert rows[0]['measured'] is None
        # Absent branches are not scientific failures.
        other=dict(q,node='unrun',id='px')
        rows=audit([other],[],{'unrun':{'status':'pending'}},campaign,[],dest)
        assert rows[0]['verdict']=='not run'
        unrun_pending=dict(pending,node='unrun',id='px')
        rows=audit([other],[],{'unrun':{'status':'pending'}},campaign,[unrun_pending],dest)
        assert rows[0]['verdict']=='not run', 'an audit placeholder is not an experiment'
        # A mismatched archived source must fail, rather than certify a score.
        (dest/'program-sources'/source['sha256']).write_text('{}')
        try:
            audit([q],[],{'n01':{'status':'done'}},campaign,[record],dest)
        except (ValueError,AssertionError):
            pass
        else:
            raise AssertionError('tampered source accepted')
    spec=json.loads((Path(__file__).parent/'blocks93.json').read_text())
    r8=next(b for b in spec['blocks'] if b['id']=='R8')
    assert 'n19b' in r8['core'] and 'n19b' in spec['required_followups']
    from qualifications94 import blockers, REQUIRED
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)
        assert len(blockers(dest)) == len(REQUIRED)
        payload=b'owner final evidence'
        (dest/'evidence').write_bytes(payload)
        records={key:dict(status='final',explanation='qualified owner read',evidence=[dict(
            archive='evidence',sha256=hashlib.sha256(payload).hexdigest())]) for key in REQUIRED}
        (dest/'manifest.json').write_text(json.dumps(records))
        assert blockers(dest) == []
        (dest/'evidence').write_bytes(b'changed')
        assert len(blockers(dest)) == len(REQUIRED)
    print('n94 source precedence, suspension, not-run, integrity and R8 scope passed')

if __name__=='__main__': main()
