import unittest
import numpy as np
from . import host,port,search
from .records import RULES


class TestSearch(unittest.TestCase):
    def test_physics(self):
        for k in RULES:
            d=host.device(314,k)
            mode,rows=host.reference(d)
            a=np.array([[mode]+sum(rows,[])])
            for x,y in host.goals(314,k):
                self.assertEqual(((search.simulate(a,x)[0]+d[2])%7).tolist(),y)
            x=np.random.default_rng(311).integers(0,8,size=(400,6))
            x[:,-1]=np.arange(400)%13
            self.assertEqual(search.simulate(a,x)[0].tolist(),
                             [(host.answer(d,v)-d[2])%7 for v in x.tolist()])

    def test_mutations(self):
        r=np.random.default_rng(215)
        a=search.bank(r,120)
        for n in (1,2):
            b=search.mutate(r,a,n==2)
            self.assertTrue(((a!=b).sum(1)==n).all())
            self.assertTrue((a[:,0]==b[:,0]).all())
            self.assertTrue((np.abs(b[:,1:])<=1).all())

    def test_early(self):
        d=host.device(316,'Code')
        x=port.OPEN*8
        y=[host.answer(d,v)for v in x]
        s,z=search.solve(x,y)
        self.assertTrue(z['direct'])
        self.assertEqual(s,host.reference(d))
