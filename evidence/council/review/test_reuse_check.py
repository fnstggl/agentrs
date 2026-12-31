"""Adversarial arithmetic and packet fixtures for the transfer reader."""
import math
import unittest
from collections import Counter
if __package__:
    from . import reuse_check as c
else:
    import reuse_check as c


class TransferTest(unittest.TestCase):
    def setUp(self):
        self.rank = (tuple(range(25)),)
        self.x = c.d.fixed()
        self.y = list(c.s.signals(self.x,True,self.rank))

    def test_binding_and_treatment(self):
        original = c.s.ranks([self.rank[0]]*3)
        for g in range(376500,376508):
            a = c.d.physical(g,original)
            self.assertEqual(c.d.logical(g,[list(c.d.binding(g))]),[list(range(25))])
            self.assertEqual(c.s.signals(self.x,True,a),
                             c.s.signals(c.d.logical(g,self.x),True,original))
            u = c.d.treatments(g-1000,original)
            self.assertEqual(c.s.differences((True,u['near']),(True,original))[0],1)
            self.assertEqual(c.s.differences((True,u['reverse']),(True,original))[0],276)
        with self.assertRaises(ValueError):
            c.d.rank_bytes([[0]*25])

    def test_clock(self):
        got = c.decisions(self.x,self.y,self.rank,-1000.)
        self.assertTrue(got[0] and got[1])
        logs = []
        for flag in (False,True):
            z = c.s.signals(self.x,flag,self.rank)
            logs.append(math.log(sum(math.prod((off,on)[b]/100 if y else
                 1-(off,on)[b]/100 for b,y in zip(z,self.y)) for off,on in c.p.HEADS)/18))
        for a,b in zip(logs,got[2]):
            self.assertAlmostEqual(a,b,places=11)
        blank = c.decisions([[0]*9],[0]*8,self.rank,0.)
        self.assertEqual(blank[:2],(False,False))
        self.assertEqual(blank[2][0],blank[2][1])

    def test_denial(self):
        answer = c.decisions(self.x,self.y,self.rank,0.)
        fee = dict(cpu=.25,wall=.5,kib=1)
        base = dict(raw='cold',cost=fee)
        record = dict(raw='cold',fee=fee,bytes=24,sha=c.s.digest(bytes(range(1,25))),
                      ll=answer[2],evidence=answer[3],appeal=True,accept=False,
                      cost=dict(cpu=.5,wall=1.,kib=1))
        c.packet(record,self.rank,True,answer,base,Counter())
        for key,val in dict(raw='other',accept=True,bytes=72,sha='wrong',cost=fee,
                             ll=[0.,0.],appeal=False,evidence=0.).items():
            with self.assertRaises(ValueError):
                c.packet({**record,key:val},self.rank,True,answer,base,Counter())


if __name__=='__main__':
    unittest.main()
