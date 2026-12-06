"""N100 lifecycle policy. No inference of failure from elapsed time or arm counts."""
CLOSING_NODES = ('n27', 'n17', 'n03', 'n11', 'n16i')


def node_closed(node, record):
    """Owners may close with gaps; cancellation/failure needs the owner explanation."""
    status = record.get('status')
    if status == 'done':
        return True
    return (node in CLOSING_NODES and status in ('failed', 'cancelled')
            and bool((record.get('summary') or '').strip()))


def closing_rows(nodes):
    return [dict(node=n, status=nodes.get(n, {}).get('status', 'missing'),
                 final=node_closed(n, nodes.get(n, {})),
                 owner_outcome=nodes.get(n, {}).get('summary') or '',
                 finished_at=nodes.get(n, {}).get('finished_at')) for n in CLOSING_NODES]
