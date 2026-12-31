import unittest
import numpy as np
from . import host,buy,port,fit
from .constraints import Evidence


class Verification(unittest.TestCase):
    def test_all_intervals(self):
        r=np.random.default_rng(17)
        x=host.sessions(r,(32,16)).tolist()
        for m in (2,3):
            w=r.integers(4,9,size=20).tolist()
            y=[host.response([m,w],1,word,16+i%3) for i,word in enumerate(x)]
            s=Evidence(x,y,m)
            self.assertEqual(s.hard,0)
            for choice in [w]+r.integers(4,9,size=(10,20)).tolist():
                cols=[[host.response([m,choice],1,word,j)==a for j in port.SPACE]
                      for word,a in zip(x,y)]
                self.assertEqual(s.verify(choice)['spans'],list(map(sum,cols)))

    def test_stable(self):
        for m in range(4):
            t=buy.acquire([m,[6]*20 if m>=2 else []],1,[17]*32,'adapt',0)
            x,y=t['x'][:16],t['y'][:16]
            a=fit.release(x,y,'joint')
            b=fit.release(x,y,'joint')
            self.assertEqual(a,b)
            self.assertEqual(a['spec'][0],m)
