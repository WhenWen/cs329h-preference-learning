"""q0086 exact zero-event bounds on independent MT questions, compute only."""
import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path


def panel(rows, expected_ids):
    expected = set(expected_ids)
    if not expected or not set(rows) <= expected:
        raise ValueError('Empty expected panel or unexpected item')
    questions = defaultdict(set)
    for id in expected:
        question, turn = id.rsplit('-', 1)
        questions[question].add(turn)
    if any(turns != {'1', '2'} for turns in questions.values()):
        raise ValueError('Expected exactly two frozen turns per MT question')
    for f in rows.values():
        if any(f[k] not in (0, 1) for k in ('no_condorcet', 'any_cycle')):
            raise ValueError('Invalid event flag')
    complete = set(rows) == expected
    no_winner = sum(f['no_condorcet'] for f in rows.values())
    question_events = {id.rsplit('-', 1)[0] for id, f in rows.items() if f['no_condorcet']}
    # Exact zero-success one-sided Clopper-Pearson bound: (1-u)^n = alpha.
    upper = -math.expm1(math.log(.05)/len(questions)) if complete and no_winner == 0 else None
    return dict(items=len(rows), expected_items=len(expected), complete=complete,
                expected_questions=len(questions), no_winner_turns=no_winner,
                no_winner_questions=len(question_events),
                directed_cycle_turns=sum(f['any_cycle'] for f in rows.values()),
                cycle_with_condorcet_turns=sum(f['any_cycle'] and not f['no_condorcet'] for f in rows.values()),
                zero_observed=no_winner == 0, question_upper95=upper, turn_upper95=upper,
                missing_ids=sorted(expected-set(rows)))


def write_reports(paired, out):
    from sim.n22.robustness import groups
    expected_ids = next(g['expected_ids'] for g in groups() if g['dataset']=='mt')
    grouped = defaultdict(dict)
    for row in paired:
        for side in ('new', 'baseline'):
            key = (row['judge'], row['mode'], side)
            if row['id'] in grouped[key]:
                raise ValueError(f'Duplicate paired item {key} {row["id"]}')
            grouped[key][row['id']] = row[side]
    if not grouped:
        raise ValueError('No paired flags; not a scientific result')
    table = [dict(judge=j, mode=m, side=s, **panel(rows, expected_ids))
             for (j, m, s), rows in sorted(grouped.items())]
    out = Path(out)
    (out/'zero-event-bounds.json').write_text(json.dumps(table, indent=2))
    with (out/'zero-event-bounds.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    lines = ['# q0086: zero observed is not zero prevalence', '',
             'Independent unit: MT-Bench question, with two turns. For a complete zero-event panel,',
             'the exact one-sided 95% question-level upper bound is 1 - 0.05^(1/80).',
             'The event is at least one no-winner turn. The same upper bound applies conservatively',
             'to the turn-level rate; the 160 turns are not independent binomial trials.',
             'The requested empirical bootstrap and paired contrasts are retained in precision-and-trace.csv.',
             'Partial panels receive no full-panel bound. Directed cycles below a winner are counted separately.', '']
    for r in table:
        if r['side'] != 'new': continue
        lines.append(f"- {r['judge']} {r['mode']}: {r['no_winner_turns']}/{r['items']} no-winner turns; "
                     f"{r['directed_cycle_turns']} directed-cycle turns, including {r['cycle_with_condorcet_turns']} with a Condorcet winner. "
                     f"Question upper95={r['question_upper95']}; implied turn upper95={r['turn_upper95']}; complete={r['complete']}.")
    (out/'ZERO-EVENTS.md').write_text('\n'.join(lines)+'\n')
    return table


def main():
    import unittest
    from sim.n22 import test_robustness, test_zero_events
    from sim.n22.robustness import progress, write_result
    ap = argparse.ArgumentParser(); ap.add_argument('--input', required=True)
    ap.add_argument('--source-run', required=True); a = ap.parse_args()
    out = Path(os.environ['LOOP_RUN_DIR']); out.mkdir(parents=True, exist_ok=True)
    progress(out, 0, {'phase':'controls'})
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m)
                               for m in (test_robustness, test_zero_events))
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise RuntimeError('Scientific controls failed')
    paired = [json.loads(s) for s in Path(a.input).read_text().splitlines()]
    progress(out, .3, {'phase':'question_bounds', 'source_run':a.source_run})
    table = write_reports(paired, out)
    target = next(r for r in table if r['judge']=='Qwen/Qwen3.5-122B-A10B'
                  and r['mode']=='eight_trace_probability_mean' and r['side']=='new')
    metrics = dict(q0086_control_pass=1, zero_event_question_upper95_122b=target['question_upper95'],
                   zero_event_turn_upper95_122b=target['turn_upper95'],
                   directed_cycle_turns_122b=target['directed_cycle_turns'],
                   cycle_with_condorcet_turns_122b=target['cycle_with_condorcet_turns'])
    write_result(out, metrics, dict(source_run=a.source_run, independent_unit='MT question',
                                   alpha=.05, note='Zero-event analytic reporting; no new inference'))
    progress(out, 1, metrics)


if __name__ == '__main__': main()
