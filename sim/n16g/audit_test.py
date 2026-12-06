import unittest
from sim.n16g.unit_audit import winner_flags, matched_difference, accept_record

class AuditTests(unittest.TestCase):
 def test_probability_saturation_is_not_primary_logit_averaging(self):
  from sim.n16.analysis import position_views
  P,_,_=position_views(2,[dict(i=0,j=1,first=dict(p_a=1.,logit_a=100.,logit_b=0.),reverse=dict(p_a=1.,logit_a=80.,logit_b=0.))])
  self.assertEqual(winner_flags(P['average']),(1,0))
  self.assertEqual(winner_flags(P['logit_average']),(0,0))
 def test_tie_is_not_weak_cycle(self):
  self.assertEqual(winner_flags([[.5,.5],[.5,.5]]),(1,0))
 def test_cycle_and_transitive(self):
  self.assertEqual(winner_flags([[.5,.8,.2],[.2,.5,.8],[.8,.2,.5]]),(1,1))
  self.assertEqual(winner_flags([[.5,.8,.8],[.2,.5,.8],[.2,.2,.5]]),(0,0))
 def test_judges_not_shards(self):
  rows=[dict(judge='a',mode='on',strict_count=1,observed=4),dict(judge='a',mode='off',strict_count=0,observed=4),dict(judge='b',mode='on',strict_count=0,observed=4),dict(judge='b',mode='off',strict_count=1,observed=4)]
  self.assertEqual(matched_difference(rows,['a','b'],4),0)
  with self.assertRaises(ValueError):matched_difference(rows[:-1],['a','b'],4)
 def test_duplicate_is_never_silently_counted(self):
  seen={};accept_record(seen,('a','on','mt','id'),{'x':1})
  with self.assertRaises(ValueError):accept_record(seen,('a','on','mt','id'),{'x':1})
if __name__=='__main__':unittest.main()
