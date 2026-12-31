"""Small synthetic challenges for the public receiver audit."""
from fractions import Fraction
import itertools
import math
import unittest

if __package__:
    from . import receiver_check as r
else:
    import receiver_check as r


class TestReceiver(unittest.TestCase):
    def test_packet(self):
        self.assertEqual(r.fragment([5]),'02')
        masks = sorted(r.PACK)[:16]
        self.assertEqual(r.fragment(masks)[:8],'01021203')
        for bad in ([],[7],[True],masks[::-1],masks[:15]+[masks[0]]):
            with self.assertRaises(ValueError):
                r.fragment(bad)
        t = r.colors(900,masks)
        self.assertEqual(len(set(t['near']) ^ set(masks)),2)
        self.assertEqual(t['intact'],t['restored'])
        self.assertEqual(t,r.colors(900,masks))

    def test_order(self):
        x = [*r.s.OPEN,*([[3,0]*4]*3),[1,2]*4]
        self.assertEqual(r.decode_order(x),([3],1))
        # All twelve pairs 0,j with j=1,...,12 reveal the lead rank.
        seen = [1+(1<<i) for i in range(1,13)]
        probes = [[tok for m in seen[i:i+4] for tok in [m,0]] for i in (0,4,8)]
        x = [*r.s.OPEN,*probes,[1,2]*4]
        decoded,n = r.decode_order(x)
        self.assertEqual(n,math.comb(108,4))
        self.assertEqual(decoded,sorted(seen+[8193,16385,32769,6]))
        other = sorted(seen+list(r.PACK)[-4:])
        for posted in (False,True):
            self.assertEqual(r.s.clean(x,decoded,posted),r.s.clean(x,other,posted))
        for i,j,v in [(2,1,3),(2,2,3),(5,0,2)]:
            broken = [w.copy() for w in x]
            broken[i][j] = v
            with self.assertRaises(ValueError):
                r.decode_order(broken)

    def test_votes(self):
        y = [[1]*8,[1]*8,[1]*8,[1]*7+[0],[0]*8,[0]*4+[1]*4]
        self.assertEqual(r.votes(y),dict(flip=0,anchor_errors=8,votes=15,
                           mode_votes=4,mode='Adjacent',accepted=True))
        y[3][0] = y[5][-1] = 0
        self.assertFalse(r.votes(y)['accepted'])
        self.assertEqual(r.votes(y)['mode'],'Posted')

    def test_marginal(self):
        x,y = [[1,2,1,2]],[[0,1,1,0]]
        evidence = r.Evidence(x,y)
        for posted, z in [(False,[0,1,1,1]),(True,[0]*4)]:
            subtotal = 0
            for f,m,flip in itertools.product((2,5,10),(2,5,10),(False,True)):
                seq = [100-m if bit else f for bit in z]
                subtotal += math.prod(Fraction(p if obs^flip else 100-p,100)
                                      for p,obs in zip(seq,y[0]))
            self.assertEqual(Fraction(evidence.mass([3],posted),evidence.denominator),subtotal/18)
        base = dict(normal_log_smc=[-60,-60],normal_log_lower=[-61,-61])
        stable = dict(gain_log_evidence=[0,0])
        mass = evidence.normalizer(base,stable)
        self.assertLessEqual(evidence.bid([3])[0],mass*2.5)
        tied = r.Evidence([[0,0]],[[0,1]])
        self.assertEqual(tied.bid(sorted(list(r.PACK)[:16]))[1],False)

    def test_physical(self):
        # Alternating one-bit frames trigger only under continuous updating.
        g = 33
        for posted in (False,True):
            device = r.s.Logger((3,),posted,2,95)
            w,y = r.simulate(g,device,[[0,1,2,1]])
            self.assertEqual(y,[[2,2]+([2,2] if posted else [95,95])])
            self.assertNotEqual(w[0][0],0)
            self.assertEqual((w[0][0]^w[0][1]).bit_count(),1)
            self.assertEqual((w[0][1]^w[0][2]).bit_count(),2)

    def test_charge(self):
        item = dict(cpu=.5,wall=1.,kib=256)
        p = dict(extra=item,cost=dict(cpu=1.5,wall=3.,kib=256))
        t = dict(tx=item,cost=item)
        f = dict(common=item)
        self.assertTrue(r.costs(p,f,t,True))
        with self.assertRaises(ValueError):
            r.costs(p,f,t,False)


if __name__=='__main__':
    unittest.main()
