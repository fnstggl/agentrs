import unittest
from itertools import product
from unittest.mock import patch
import numpy as np
from . import project as p,search,buy,train,judgment as j


class Projection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t=buy.unit(2400161,'Capture','plain')
        cls.x,cls.y=t['x'][:16],t['y'][:16]
        cls.u=search.paths()
        cls.bank=search.pool(cls.x,cls.y,2,64,force=True)[0][1:]

    def test_colors(self):
        score=np.random.default_rng(512).normal(size=768)
        out,v,trace=p.geometry(self.x,self.y,self.u,score,self.bank,True)
        self.assertEqual(128*trace['profiles'],trace['colors'])
        for row,winner in zip(trace['rows'],trace['payoff'],strict=True):
            bank=np.tile(row[3:],(128,1))
            bank[:,11:]=list(product(range(2),repeat=7))
            flip=(np.sum(search.simulate(bank,self.x)!=self.y,axis=(1,2))*2>64)
            z=search.simulate(bank,self.u).reshape(128,-1)^flip[:,None].astype('u1')
            val=(z*2.-1.)@score
            self.assertAlmostEqual(float(val.max()),winner,places=8)
        self.assertAlmostEqual(v*768,max(trace['payoff']),places=8)

    def test_check(self):
        s=np.zeros(768)
        for v in ([],self.bank[:,:-1],np.tile(self.bank,(2,1)),self.bank+400):
            self.assertRaises(ValueError,p.geometry,self.x,self.y,self.u,s,v,False)
        s[0]=np.nan
        self.assertRaises(ValueError,p.geometry,self.x,self.y,self.u,s,self.bank,True)

    def test_protection(self):
        inputs=p.prepare(self.x,self.y)
        a=np.random.default_rng(389).normal(scale=.1,size=(3,j.WIDTH))
        with patch.object(train,'load',return_value=a):
            for m in p.MODES:
                spec,w=p.synthesize(0,self.x,self.y,inputs,m)
                if m!='free':
                    self.assertEqual(spec[:2],w['anchor'][:2])
                self.assertGreaterEqual(w['after'],w['before'])
