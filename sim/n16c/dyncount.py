"""Cell counts for n16b-style dynamics outputs: strict, resolved-only and stable-slow (small starts, score-eligible)."""
from collections import Counter

SLOW = ('slow', 'timeout', 'unresolved')


def count_cells(rows):
    small = [r for r in rows if r.get('start') == 'small' and r.get('score_eligible', True)]
    res = [r for r in small if r.get('resolved')]
    unres = [r for r in small if not r.get('resolved')]
    out = dict(n_small=len(small), n_agree=sum(bool(r.get('agree')) for r in small),
               n_resolved=len(res), n_agree_resolved=sum(bool(r.get('agree')) for r in res),
               n_unresolved=len(unres),
               n_stable_slow=sum(r.get('theory') == 'stable' and r.get('label') in SLOW for r in unres),
               n_sign_unresolved_slow=sum(r.get('theory') == 'sign-unresolved' and r.get('label') in SLOW for r in unres),
               n_unstable_unresolved=sum(r.get('theory') == 'unstable' for r in unres),
               n_definite_unstable_small=sum(r.get('kind') == 'flow' and r.get('theory') == 'unstable' for r in small))
    out['strict'] = out['n_agree'] / out['n_small'] if out['n_small'] else None
    out['resolved_only'] = out['n_agree_resolved'] / out['n_resolved'] if out['n_resolved'] else None
    out['unresolved_by'] = {f'{k[0]}|{k[1]}|{k[2]}': v for k, v in Counter((r.get('kind'), r.get('theory'), r.get('label')) for r in unres).items()}
    return out
