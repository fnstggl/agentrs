import unittest
import numpy as np
if __package__:
    from . import gate_math as g
else:
    import gate_math as g
m=g.m


def direct(p,mode,mask,word):
    edges=set()
    result=[]
    for token in word:
        a,b=m.ARCS[p[token]]
        conflict=(b,a) in edges
        result.append(int(conflict))
        if conflict:
            if mode==2:
                continue
            edges={(i,j) for i,j in edges if j!=a}
        first={a}|{i for i,j in edges if j==a and mask>>a&1}
        last={b}|{j for i,j in edges if i==b and mask>>b&1}
        edges.update((i,j) for i in first for j in last)
    return result


class Gate(unittest.TestCase):
    def test_subsets(self):
        x=m.rng(10901).integers(30,size=(20,36))
        p=m.rng(9001).permutation(30).tolist()
        for mode in (2,3):
            bank=g.sweep([mode,p],x)
            np.testing.assert_array_equal(bank[-1],m.simulate([mode,p],x))
            np.testing.assert_array_equal(bank[0],m.simulate([mode+2,p],x))
            for mask in range(64):
                np.testing.assert_array_equal(bank[mask],[direct(p,mode,mask,w) for w in x])
                spec=[mode+4,p,mask]
                np.testing.assert_array_equal(bank[mask],g.simulate(g.transformed(spec),x))

    def test_fixed(self):
        p=list(range(30))
        for mode in (2,3):
            target=[mode,p]
            for mask in range(64):
                for other in (p,m.TRANSPOSE.tolist()):
                    witness=g.proof(target,[mode+4,other,mask])
                    self.assertEqual(witness is None,mask==63 and (p==other or mode==2))
            self.assertEqual(len(g.proof(target,[8,[]])),2)
            q=p.copy()
            q[0],q[5]=5,0
            self.assertEqual(len(g.proof(target,[mode+4,q,0])),3)

    def test_gate_deletion(self):
        cases=[[m.INDEX[t] for t in [(0,2),(1,0),(0,1),(2,0)]]]
        p=list(range(30))
        for mask in range(64):
            self.assertEqual(g.simulate([7,p,mask],cases)[0,-1],1)


if __name__=='__main__':
    unittest.main()
