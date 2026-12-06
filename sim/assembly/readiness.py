"""Pure readiness checks, exercised on the CPU host before rendering."""
REQUIRED_BLOCKS = {str(i) for i in range(1, 13)} | {'R5', 'R6', 'R7', 'R8'}

def readiness(status, nodes, required_followups):
    blockers = []
    by = {s['block']: s for s in status}
    for key in sorted(REQUIRED_BLOCKS):
        if key not in by or not by[key]['final']:
            blockers.append('block ' + key + ' is not final')
    for node in required_followups:
        state = nodes.get(node, {}).get('status')
        if state != 'done':
            blockers.append(f'{node}: {state or "missing"}')
    return blockers
