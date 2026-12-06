"""q0086 controls; execute on compute hosts."""
import math
import unittest
import numpy as np
from sim.n22.robustness import flags


class ZeroEventControls(unittest.TestCase):
    def test_exact_independent_question_bound(self):
        from sim.n22.zero_events import panel
        ids = ['mt-1-1', 'mt-1-2', 'mt-2-1', 'mt-2-2']
        rows = {id: {'no_condorcet': 0, 'any_cycle': 0} for id in ids}
        s = panel(rows, ids)
        self.assertAlmostEqual(s['question_upper95'], 1-math.sqrt(.05))
        self.assertEqual(s['turn_upper95'], s['question_upper95'])
        self.assertNotAlmostEqual(s['turn_upper95'], 1-.05**.25)
        rows.pop(ids[-1])
        self.assertIsNone(panel(rows, ids)['question_upper95'])

    def test_cycle_below_winner_is_counted(self):
        from sim.n22.zero_events import panel
        P = np.full((4,4), .5)
        P[0,1:] = .9; P[1:,0] = .1
        for i,j in [(1,2),(2,3),(3,1)]: P[i,j]=.8; P[j,i]=.2
        f = flags(P)
        s = panel({'mt-1-1': f, 'mt-1-2': f}, ['mt-1-1','mt-1-2'])
        self.assertEqual(s['no_winner_turns'], 0)
        self.assertEqual(s['directed_cycle_turns'], 2)
        self.assertEqual(s['cycle_with_condorcet_turns'], 2)
        self.assertAlmostEqual(s['question_upper95'], .95)

    def test_positive_event_has_no_zero_event_bound(self):
        from sim.n22.zero_events import panel
        s = panel({'mt-1-1': {'no_condorcet':1,'any_cycle':1},
                   'mt-1-2': {'no_condorcet':0,'any_cycle':0}}, ['mt-1-1','mt-1-2'])
        self.assertEqual(s['no_winner_questions'],1)
        self.assertIsNone(s['question_upper95'])


if __name__ == '__main__': unittest.main()
