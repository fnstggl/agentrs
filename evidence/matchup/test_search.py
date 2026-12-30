import unittest
from lab.graph import Program
from lab.integer_batch import run
from . import features,search,host,compile
import numpy as np


class Test(unittest.TestCase):
    def test_parity(self):
        for h in range(66131,66137):
            tape=host.stream(h,'probe',64,10)
            for g,f in host.draw(h).values():
                vm=compile.build(g)
                x=[compile.encode(*a) for a in tape]
                result=run(vm,x)
                np.testing.assert_equal(result,[vm.run(w) for w in x])
                np.testing.assert_equal(result[:,-1],features.predict([g],tape)[0])

    def test_guards(self):
        for op in (['repeat',0,50000,0,3],['gather',0,[1,2]],['affine',0,2**30,0]):
            vm=Program(dict(initial=[],nodes=[['input'],op],out=1))
            with self.assertRaises(ValueError):
                run(vm,[[2],[3]])
            with self.assertRaises(ValueError):
                vm.run([2])

    def test_paths(self):
        h=66131
        tapes=host.public(h)[0]+host.public(h)[1]
        for g,f in host.draw(h).values():
            rows=[[a,b,host.answer(g,f,a,b)] for a,b in tapes]
            graphs,recs=search.controls(rows)
            self.assertEqual(recs['library']['count'],13777)
            m,x=search.design(rows)
            for k,z in graphs.items():
                idx=[2*features.INDEX[tuple(a[:3])]+int(a[-1]>0) for a in z]
                self.assertEqual(len(set(search.G[idx])),len(z))
                y=features.predict([z],tapes)[0]
                np.testing.assert_equal(m+x[idx].sum(0)>0,y==features.signals(rows)[1])
                if k in ('beam','random') and z:
                    self.assertIn(sum(d for i,j,d,s in z),(0,3))
                    self.assertEqual(len(z),6)
                    r=recs[k]
                    self.assertAlmostEqual(r['levels'][-1]['cost'][r['k']],search.rank(m+x[idx].sum(0)))


if __name__=='__main__':
    unittest.main()
