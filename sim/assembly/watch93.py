"""Agent-host I/O and scheduler orchestration only; all rendering runs on CPU hosts.

Run in a durable worktree. The state file records in-flight runs before waiting, so
restart resumes that job instead of submitting duplicate renders.
"""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

CLI = ['/scr/kaiyue/iris-gateway-venv/bin/python', '-m', 'research_loop.cli']
HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
FOCUS = {'n01','n01e','n02','n03','n04','n04c','n05','n05d','n05e','n06','n06b',
         'n07','n07b','n08','n08b','n08d','n09','n09b','n09d','n10','n10b','n11','n12','n12b',
         'n13','n13b','n14','n15','n15b','n16','n16b','n16d','n16e','n16f','n16g','n17','n17b','n18','n18b','n19','n19b',
         # n96: last open extensions and the agent-launched arms they own (matched by arm-name prefix).
         'n06c','n06f','n16c','n16h','n16i','j0460',
         # n97: floor frontier, full-denominator averaging, lag factorial.
         'n16k','n16l','n16j',
         # n97 round 2 (rulings 00:30/00:45): real-data robustness tests and prior-work extensions.
         'n20','n21','n22','n23','n24','n25','n26','n27','n28','n29',
         'n97-target-bias','n97-posaware'}  # arm-name prefix only: never 'n97' itself, whose event passes would retrigger forever

def call(args):
    p = subprocess.run(args, cwd=REPO, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, check=False)
    print(p.stdout, flush=True)
    p.check_returncode()
    return p.stdout

def signature(records, shared):
    rows = [json.loads(x) for x in (records/'ledger.jsonl').read_text().splitlines()]
    finished = [(r['id'], r['status']) for r in rows
                if r['status'] in ('done','failed','cancelled') and
                (r['node'] in FOCUS or any(r['arm'].startswith(n+'-') for n in FOCUS))]
    states = json.loads((records/'state.json').read_text())['nodes']
    # Full owner summary changes can arrive after node status changes.
    owners = {n: {k:states.get(n,{}).get(k) for k in ('status','summary')} for n in sorted(FOCUS)}
    notes = [(str(p), p.stat().st_mtime_ns) for p in sorted((shared/'results/sections').glob('*.md'))]
    sources=[(str(p),p.stat().st_mtime_ns) for folder in ['results/proposer','results/n16b/r7166','results/n16/scoring-j0266'] for p in sorted((shared/folder).glob('*')) if p.is_file()]
    program = [(name, (records/name).read_text()) for name in ('predictions.jsonl','scores.json')]
    qualification = shared/'results/sections/assembly-qualifications.json'
    qualification_mtime = qualification.stat().st_mtime_ns if qualification.exists() else None
    return json.dumps([finished,owners,notes,sources,program,qualification_mtime],sort_keys=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--records',type=Path,required=True)
    p.add_argument('--shared',type=Path,required=True)
    p.add_argument('--state-dir',type=Path,required=True)
    p.add_argument('--stop-utc',default=None)
    p.add_argument('--initial-run')
    a=p.parse_args(); a.state_dir.mkdir(parents=True,exist_ok=True)
    lock=(a.state_dir/'watch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=a.state_dir/'watch-state.json'
    state=json.loads(path.read_text()) if path.exists() else {'inflight':a.initial_run}
    def save():
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=1));tmp.replace(path)
    stop=dt.datetime.fromisoformat(a.stop_utc) if a.stop_utc else None
    checkpoints=['2026-11-29T05:40:00+00:00','2026-11-29T06:00:00+00:00']
    while stop is None or dt.datetime.now(dt.timezone.utc)<stop:
        try:
            if (a.shared/'results/READY').exists() and not state.get('ready_notified'):
                call(CLI+['infra','Assembly READY exists with all required evidence; please requeue n90 for formal close. See shared/results/rolling/n93-latest.json.'])
                state['ready_notified']='READY exists; requested n90; continue after-delivery evidence updates';save()
            if state.get('inflight'):
                run=state['inflight']
                reply=json.JSONDecoder().raw_decode(call(CLI+['arm-result',run]).lstrip())[0]
                if reply['status']=='done':
                    dest=a.state_dir/'fetch'/run
                    call(CLI+['fetch',run,'keep/run/*','result.json','progress.jsonl','--to',str(dest)])
                    call([sys.executable,str(HERE/'publish93.py'),'--shared',str(a.shared),'--run',run,'--fetched',str(dest)])
                    state['published']=run
                    state['last_signature']=state.get('submitted_signature','')
                    state['inflight']=None
                    state['checkpoints']=sorted(set(state.get('checkpoints',[])+state.pop('submitted_checkpoints',[])))
                    state.pop('last_error',None)
                    save()
                elif reply['status'] in ('failed','cancelled'):
                    state['last_failure']={'run':run,'result':reply}
                    state['inflight']=None;save()
                    # Never loop indefinitely on a broken implementation.
                    call(CLI+['infra',f'n93 assembly watcher: {run} failed; inspect {path}. No result was published.'])
                    return
                else:
                    time.sleep(30);continue
            current=signature(a.records,a.shared)
            now=dt.datetime.now(dt.timezone.utc)
            due=[x for x in checkpoints if dt.datetime.fromisoformat(x)<=now and x not in state.get('checkpoints',[])]
            if current!=state.get('last_signature') or due:
                stamp=now.strftime('%m%d-%H%M%S')
                call([sys.executable,str(HERE/'pass93.py'),'--records',str(a.records),'--shared',str(a.shared),'--pass-name','pass-n93-'+stamp])
                call([sys.executable,str(HERE/'snapshot99.py'),'--records',str(a.records),'--shared',str(a.shared)])
                call([sys.executable,str(HERE/'snapshot_delivery100.py'),'--records',str(a.records)])
                call(['git','add','sim/assembly/inputs'])
                # Captured source plus immutable arm commit preserve every snapshot.
                subprocess.run(['git','commit','--allow-empty','-qm','N93 evidence snapshot '+stamp],cwd=REPO,check=True)
                reply=call(CLI+['arm','--dir',str(REPO),'--name','n100-event-pass-'+stamp,
                         '--question','n100 after-06:30 delivery update: retain final-with-named-gaps sections; show late evidence and verdict changes',
                         '--device','cpu','--chips','1','--no-wait','--','bash','sim/assembly/run100delivery.sh'])  # j0761: no --node: it needs --after parents, and loop.lifecycle_holds keeps n100 open
                runs=re.findall(r'\br\d{4,}\b',reply)
                if not runs: raise RuntimeError('No run id in arm response; inspect log before retry')
                state.update(inflight=runs[-1],submitted_signature=current)
                state['submitted_checkpoints']=due
                save()
            time.sleep(30)
        except Exception as exc:
            state['last_error']=repr(exc);save()
            print('Watcher stopped safely:',repr(exc),flush=True)
            call(CLI+['infra',f'n93 assembly watcher stopped: {exc}; log/state at {a.state_dir}. Please repair/resume the durable watcher.'])
            return
    state['stopped']='Stop time reached; unfinished blocks still require event passes';save()

if __name__=='__main__':main()
