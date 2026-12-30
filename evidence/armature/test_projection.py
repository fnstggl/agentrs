from random import Random
import unittest
import numpy as np
from . import host
from .compile import build,unpack
from .projection import (OPTIONS,AXES,decode,rotations,coefficients,displacement,trace,
                         PERP,integer_chain,eligible,search)


def toy(i):
    r=Random(14766+i)
    c=r.sample(range(6),6)
    pairs=[sorted([c[j],c[j-1]]) for j in range(6)]
    r.shuffle(pairs)
    links=[]
    for k,d in enumerate(pairs):
        axis=r.choice([z for z in AXES if not k or abs(links[-1][0])!=abs(z)])
        links.append([axis,[r.randint(-4,4) for _ in range(3)],d,int(k%2==1)])
    x=[[r.randrange(12) for _ in range(6)] for j in range(16)]
    paid=[[u,host.answer(links,[-6,3,1],u)] for u in x]
    return links,x,paid


class Projection(unittest.TestCase):
    def test_linearization(self):
        for i in range(16):
            links,x,paid=toy(i)
            vm=build(links)
            for t,seq in paid:
                observed=[unpack(y) for y in vm.run(t+[12])]
                np.testing.assert_equal(np.array(observed)+[-6,3,1],seq)
            R=rotations(x)
            y=displacement(paid)
            np.testing.assert_equal(trace(R,links),y)
            path=decode(links)
            for k,key in enumerate(path):
                self.assertIn(key,eligible(path[:k],True))
            suffix=np.cumsum([z[1] for z in links[::-1]],axis=0)[::-1]
            v=np.take_along_axis(suffix,PERP[list(path)],axis=1).ravel()
            X=coefficients(R,path)
            np.testing.assert_equal(X@v,y.ravel())
            recovered=integer_chain(path,v)
            np.testing.assert_equal(trace(R,recovered),y)

    def test_probe(self):
        links,x,paid=toy(270)
        for random in (False,True):
            selected,stats=search(paid,width=6,random=random)
            self.assertEqual(len(selected),6)
            vm=build(selected)
            emitted=[(t,[unpack(z) for z in vm.run(t+[12])]) for t,y in paid]
            self.assertEqual(np.sum((displacement(paid)-displacement(emitted))**2),stats['error'])
            self.assertLessEqual(stats['steps'],10**7)
            self.assertEqual(stats['levels'],search(paid,width=6,random=random)[1]['levels'])


if __name__=='__main__':
    unittest.main()
