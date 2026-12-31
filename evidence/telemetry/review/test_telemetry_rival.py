"""Reduced arithmetic and mutation tests, independent of archived outcomes."""
from itertools import product
from math import log
from random import Random
import unittest
if __package__:
    from . import telemetry_feedback as feedback,telemetry_search as readback
else:
    import telemetry_feedback as feedback,telemetry_search as readback
s,stats=feedback.s,feedback.stats


class Rival(unittest.TestCase):
    def test_mt(self):
        r=feedback.mt64(5489)
        self.assertEqual(next(r),14514284786278117030)
        self.assertEqual(next(r),4620546740167642908)

    def test_heterogeneous(self):
        r=Random(19481)
        graphs=[[False,[3],176],[True,sorted(r.sample(s.PAIRS,16)),223],[False,[32769],49]]
        x=s.OPEN+[[r.getrandbits(16) for _ in range(8)] for _ in range(9)]
        y=s.noisy(641514,'Posted',x)
        probe=[0,3,1,0,65535,1,0,2]
        w=dict(bank=448,word=probe,max_log_joint=0)
        p,entropies,_=feedback.predict(x,y,w,graphs)
        direct=[0.]*8
        ideal=[]
        for mode,edges,mass in graphs:
            paid=s.clean(x,edges,mode)
            q=s.head(s.flatten(paid),s.flatten(y))
            z=s.clean([probe],edges,mode)[0]
            for i,bit in enumerate(z):
                direct[i]+=float(q[bit])*mass/448
            ideal.append(([v^int(q[0]>q[1]) for v in z],mass/448))
        self.assertLess(max(abs(p-direct)),1e-13)
        for n in range(1,9):
            entropy=0.
            for code in product((0,1),repeat=n):
                prob=0.
                for clean,weight in ideal:
                    mismatches=sum(a^b for a,b in zip(code,clean))
                    prob+=weight*(.94**(n-mismatches))*(.06**mismatches)
                entropy-=prob*log(prob)
            self.assertAlmostEqual(entropy,entropies[n-1],places=12)
        w['max_log_joint']=-1.e12
        self.assertRaises(ValueError,feedback.predict,x,y,w,graphs)

    def test_singles(self):
        r=Random(131)
        x=s.OPEN+[[r.getrandbits(16) for _ in range(8)] for _ in range(7)]
        y=s.noisy(2814,'Rewire',x)
        first,_,peak=stats.singles(x,y)
        self.assertAlmostEqual(first,stats.joint(x,y,[False,[3]]))
        self.assertAlmostEqual(peak,max(stats.joint(x,y,[False,[edge]]) for edge in s.PAIRS[1:]))
        self.assertRaises(ValueError,stats.joint,x,y,[True,[3]])

    def test_quota_and_meter(self):
        w=dict(max_mass=.96,positive_quota=3,word=[0]*8)
        self.assertRaisesRegex(ValueError,'realization',feedback.allocation,w,[],[],False,[3])
        c=dict(cpu=1,wall=2,kib=3)
        model=dict(shared=c,emission=c,cost=dict(cpu=2,wall=4,kib=3))
        readback.measures(model)
        model['cost']['cpu']=1
        self.assertRaises(ValueError,readback.measures,model)


if __name__=='__main__':
    unittest.main()
