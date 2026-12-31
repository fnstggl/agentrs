"""Mutate saved data in memory to exercise the replay checks."""
from copy import deepcopy
from pathlib import Path
import unittest
import numpy as np
if __package__:
    from . import check_deployment as d,check_search as s,trace_limit as q
else:
    import check_deployment as d,check_search as s,trace_limit as q


class TestDeployment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tape,cls.fit,cls.grade=[d.t.archive(Path('changeover'),item,'active')[4]
                                    for item in ('tapes','tree','grade-tree')]

    def test_overrun(self):
        fit=deepcopy(self.fit)
        fit['caps']['16']['cost']['cpu']=15.001
        with self.assertRaisesRegex(ValueError,'eligibility'):
            d.deploy(self.tape,fit,self.grade,'tree',None)

    def test_invalid_byte(self):
        fit=deepcopy(self.fit)
        fit['caps']['32']['models']['tree']['raw']+=' '
        fit['caps']['32']['bill']['bytes']+=1
        with self.assertRaisesRegex(ValueError,'compiled identity'):
            d.deploy(self.tape,fit,self.grade,'tree',None)

    def test_invalid_grade(self):
        grade=deepcopy(self.grade)
        grade['caps']['frozen']['tree']['pred'][7]+=1
        with self.assertRaisesRegex(ValueError,'prediction'):
            d.deploy(self.tape,self.fit,grade,'tree',None)

    def test_bank_claim(self):
        fit=deepcopy(self.fit)
        fit['caps']['16']['bill']['trimmed']+=1
        with self.assertRaisesRegex(ValueError,'bank replay'):
            d.deploy(self.tape,fit,self.grade,'tree',None)

    def test_profiles(self):
        x=np.asarray([[[0,0,0],[1,1,1]],[[0,0,0],[2,0,0]]])
        y=[10.,20.5]
        v=s.objective(y,x)
        self.assertLess(v[0],1e-20)
        self.assertGreater(v[1],0.)
        np.testing.assert_array_equal(v,s.objective([-v for v in y],x))

    def test_interval(self):
        self.assertEqual(q.overlap([-5,0,3,6]),2)
        self.assertEqual(q.overlap([5,2,0,3]),4)
        self.assertEqual(q.overlap([5,2,-1,3]),3)


if __name__=='__main__':
    unittest.main()
