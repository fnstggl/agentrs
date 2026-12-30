import unittest
import numpy as np
from lab.tread_plan import gains,forecast,prevent
from lab.tread import Belief
from lab.tread_trial import practice,job,snap
from lab.tread_verify import verify


class Probe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank,cls.theta,_=practice(101)

    def test_gain_by_conditioning(self):
        t=Belief(self.bank)
        for a in range(6):
            t.add(a,0)
        pre=snap(t)
        def risk(u):
            v=u.distribution()@u.b.null[u.ids]
            return (v*(1-v)).sum()
        s,p,_=gains(t)
        base=risk(t)
        for a in np.flatnonzero(np.isfinite(s)):
            r=sum(pr*risk(forecast(t,int(a),y))
                  for y,pr in enumerate([1-p[a],p[a]]) if pr>1e-12)
            self.assertAlmostEqual(s[a],base-r,places=8)
        prevent(t)
        self.assertEqual(pre,snap(t))

    def test_branch(self):
        r=job(self.bank,self.theta,101,98,'practice',policy=prevent)
        self.assertEqual(len(r['trace']),8)
        self.assertGreater(len(r['trace'][0]['forecasts']['branches']),0)
        self.assertEqual(r['trace'][-1]['forecasts']['branches'],[])
        q=verify(r['payload'])
        self.assertEqual(q['learned']['16'],q['batch16']['16'])
