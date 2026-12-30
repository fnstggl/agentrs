import unittest,json
import numpy as np
from lab.coordinate_fit import learn
from lab.coordinates import recover,canonical,unions,synthesize
from lab.coordinate_trial import source,host
from lab.coordinate_panel import acquire,pick


class Coordinates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e,cls.u,w,_=source()
        cls.Y,cls.targets,cls.z=host(903,w)

    def test_structure(self):
        X,r=recover(self.Y)
        self.assertTrue(r['isometric'])
        for A in (X,unions(self.Y),learn(self.Y,22)[0]):
            self.assertTrue(np.array_equal(canonical(A),canonical(self.z)))

    def test_recode(self):
        g=synthesize(self.e,self.z,(1,3),[0,1,1,0])
        ref=synthesize(self.e,self.z,(1,3),[1,0,0,1])
        self.assertEqual(g.ops[:-1],ref.ops[:-1])
        for n,s in enumerate(self.z):
            for a,j in enumerate(self.e[n]):
                state,y=g.step(tuple(s.tolist()),a)
                self.assertEqual(list(state),self.z[j].tolist())
                self.assertEqual(y,s[1]^s[3])

    def test_control(self):
        X=[self.u,self.z]
        for target in self.targets.values():
            def ask(i):
                return int(target[i])
            c,r,l=acquire(X,[(i,ask(i)) for i in range(8)],ask)
            self.assertEqual(len(set(i for i,j in r)),16)
            self.assertEqual([t[0] for t in l],[i for i,b in r[8:]])
            self.assertEqual(c,pick(X,list(reversed(r))))
