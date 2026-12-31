"""Small independent decision and posterior fixtures."""
import unittest
from itertools import product
import numpy as np
if __package__:
    from . import check_single as v
else:
    import check_single as v
s=v.s
c=v.c


class Pulse(unittest.TestCase):
    def test_signatures(self):
        masks,data=s.pulses()
        self.assertEqual(len(masks),150)
        for l,k in enumerate(c.RULES):
            for z,pattern in enumerate(masks):
                p,_=c.run(c.ALL,pattern[:5],k)
                np.testing.assert_array_equal(data[l,:,z],c.sensed(p)[:,pattern[-1]])

    def test_replay(self):
        cols=[[0]*6,[-1,-1,0,0,0,1],[-1,-1,1,-1,0,1]]+[[1,-1]*3]*5
        respond=lambda w:v.response(w,cols,'Yield',1)
        t=s.buyer(respond)
        self.assertEqual(t,s.buyer(respond))
        v.check_history(t,1)
        t['events'][6]['display']=[0.]*7
        with self.assertRaises(ValueError):
            v.check_history(t,1)

    def test_ties(self):
        probes,table=s.pulses()
        hist=np.repeat(np.stack([s.census(t) for t in table])[:,None],7,axis=1)
        scores,p,m=s.score(np.full((3,7),729),hist,np.zeros((7,len(probes)),int),5,False)
        np.testing.assert_array_equal(scores[0],scores[-1])
        self.assertEqual(m,[0,0]+[729**7]*3)
        np.testing.assert_allclose(p.sum(2),1.)


if __name__=='__main__':
    unittest.main()
