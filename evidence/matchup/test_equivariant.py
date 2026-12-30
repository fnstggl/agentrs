from random import Random
import unittest
import numpy as np
from .fit import configure,new
from .equivariant import emit,remap,unmap
from . import project,host
from .compile import encode


def counterexample():
    return [[[0]*5,[0]*5,1],[[255,0,0,0,0],[15,240,0,0,0],0]]


def check_rows(model,rows,orders):
    assert rows
    original=emit(model,rows)
    for order in orders:
        changed=emit(model,remap(rows,order))
        for a,b in zip(original[:2],changed[:2]):
            if not a:
                if a!=b:
                    raise ValueError('old')
                continue
            right=unmap(np.asarray(b['edges']),np.argsort(order)).tolist()
            if dict(b,edges=right)!=a:
                raise ValueError('non-equivariant export')
    return original


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure()

    def test_witness(self):
        m=new(513342)
        rows=counterexample()
        sparse,dense,_=check_rows(m,rows,[[1,0,2,3,4,5,6,7],[7,0,1,2,3,4,5,6]])
        a,b=[17]*4+[0]*6,[1]*4+[16]*4+[0]*2
        for spec in (sparse,dense):
            vm=project.build(spec)
            u,v=remap([[a,b,0]],[1,0,2,3,4,5,6,7])[0][:2]
            self.assertEqual(vm.run(encode(a,b))[-1],vm.run(encode(u,v))[-1])
        self.assertLessEqual(np.count_nonzero(sparse['edges']),6)

    def test_no_ties(self):
        rng=Random(761332)
        m=new(513343)
        h=637955
        g,f=host.draw(h)['handoff']
        a,b,c,d=host.public(h)
        rows=[[u,v,host.answer(g,f,u,v)] for u,v in a+b+d]
        check_rows(m,rows,[rng.sample(range(8),8) for _ in range(8)])

    def test_general_ties(self):
        rng=Random(761335)
        m=new(513344)
        for mask in (1,3,7,15,31,63,127):
            rows=counterexample()
            rows[-1][1]=[mask,255-mask,0,0,0]
            check_rows(m,rows,[rng.sample(range(8),8) for _ in range(4)])


if __name__=='__main__':
    unittest.main()
