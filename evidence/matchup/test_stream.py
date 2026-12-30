import unittest
import numpy as np
from lab.graph import Program
from . import host,features
from .compile import encode,build


class Test(unittest.TestCase):
    def test_values(self):
        for h in range(11261,11265):
            tests=host.stream(h,'trial',128,10)+host.stream(h,'tiecase',10,10,True)
            w=[encode(a,b) for a,b in tests]
            for key,(z,flip) in host.draw(h).items():
                vm=Program.load(build(z).dump())
                forecast=features.predict([z],tests)[0]
                actual=[host.answer(z,flip,a,b)^flip for a,b in tests]
                self.assertEqual(forecast.tolist(),actual)
                self.assertEqual([vm.run(t)[-1] for t in w],actual)
                self.assertTrue(np.all(features.weights(features.program(features.weights(z)))==
                                       features.weights(z)))

    def test_witness(self):
        # Both directions of each elementary intervention.
        tests=[v for a in features.LINKS for v in
               (features.isolate(*a),features.isolate(*a)[::-1])]
        graphs=[[[i,j,d,s]] for i,j,d in features.LINKS for s in (-1,1)]+[[]]
        pred=features.predict(graphs,tests)
        self.assertEqual(len(np.unique(pred,axis=0)),169)
        self.assertEqual(int(pred[-1].min()),1)
        for idx,g in enumerate(graphs[:-1]):
            i,j,d,s=g[0]
            win=build(g)
            k=features.INDEX[i,j,d]*2
            for t in (k,k+1):
                self.assertEqual(host.answer(g,0,*tests[t]),pred[idx,t])
                self.assertEqual(win.run(encode(*tests[t]))[-1],pred[idx,t])
            self.assertEqual(tuple(pred[idx,k:k+2]),(int(s>0),int(s<0)))
            self.assertEqual(int(pred[idx].sum()),len(tests)-1)

    def test_masks(self):
        with self.assertRaises(ValueError):
            build([[3,3,0,1]])
        with self.assertRaises(ValueError):
            encode([0]*5,[256]*5)
        with self.assertRaises(ValueError):
            build([[1,3,0,-1]]*7)
        x=host.public(8011)[0]
        self.assertEqual(x[0][0],x[0][1])
        n,_=features.matrix(x)
        np.testing.assert_equal(n,np.zeros(8))


if __name__=='__main__':
    unittest.main()
