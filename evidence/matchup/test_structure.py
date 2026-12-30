import unittest
import numpy as np
from .structure import gram,path,dense,intervene
from .features import GROUP,matrix
from .project import quantize


class Geometry(unittest.TestCase):
    def test_design(self):
        rng=np.random.default_rng(7116)
        u=rng.integers(256,size=(32768,2,10))
        _,x=matrix(u)
        x=x.astype(float)
        # exact individual variances from ten or nine independent occurrences
        np.testing.assert_equal(np.diag(gram()),[30/8]*28+[27/8]*56)
        self.assertLess(abs(x.T@x/len(x)-gram()).max(),.15)

    def test_candidates(self):
        rng=np.random.default_rng(118)
        heads=rng.normal(size=(3,84))
        g=gram()
        for mode in ['rolling','single','final']:
            used=[]
            for k,h in enumerate(path(heads,mode)):
                w=heads[k] if mode=='rolling' else heads[-1]
                allowed=[i for i,t in enumerate(GROUP) if t not in GROUP[used]]
                variants=([used+[i] for i in allowed] if mode=='single' else
                     [used+[i,j] for i in allowed for j in allowed if i<j and GROUP[i]!=GROUP[j]])
                z=dense(h)
                self.assertAlmostEqual((w-z)@g@(w-z),h['loss'])
                self.assertEqual(h['terms'][:len(used)],used)
                self.assertEqual(h['options'],len(variants))
                def quality(i):
                    fit=np.linalg.solve(g[np.ix_(i,i)],g[i]@w)
                    return fit@g[i]@w
                self.assertAlmostEqual(quality(h['terms']),max(map(quality,variants)))
                used=h['terms']
            spec=quantize(z)
            cut,sham,restore,log=intervene(spec)
            self.assertEqual(spec,restore)
            self.assertNotEqual(cut,sham)
            self.assertEqual(np.count_nonzero(cut['edges']),5)


if __name__=='__main__':
    unittest.main()
