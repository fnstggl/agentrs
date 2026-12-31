"""Controlled simulator separate from cumulative inversion."""
from random import Random
import time,unittest
if __package__:
    from . import rival as a
else:
    import rival as a


def plant(mode,tree,tap,flip,w):
    z=[]
    debt=[0]*13
    for x in w:
        if mode in ('flat','tap'):
            v=(sum(x)+((x[tap]-x[0]) if mode=='tap' else 0))//27
        else:
            current=[x[i] for i in tree]
            cell=0
            for _ in range(3):
                layer=[]
                for j in range(0,len(current),3):
                    u=sum(current[j:j+3])+debt[cell]
                    layer.append(u//3)
                    debt[cell]=(u%3 if mode=='carry' else 0)
                    cell+=1
                current=layer
            v=current[0]
        z.append(7-v if flip else v)
    return z


def invariant(order):
    return sorted(sorted(tuple(sorted(order[k:k+3])) for k in range(i,i+9,3)) for i in range(0,27,9))


def fixture(mode,tree,flip,tap=5,fast=False):
    x=[w for w in a.OPEN]
    y=[plant(mode,tree,tap,flip,w) for w in x]
    paid=0.
    fits=[]
    for n in range(2,32):
        start=time.process_time()
        w=a.choose(x,y)
        paid+=time.process_time()-start
        assert len(w)==4 and all(len(t)==27 and all(type(v) is int and 0<=v<=7 for v in t) for t in w)
        x.append(w)
        y.append(plant(mode,tree,tap,flip,w))
        if n in (15,31):
            start=time.process_time()
            result=a.solve(x,y)
            duration=time.process_time()-start
            assert result['kind']==mode
            if mode=='tap':
                assert result['tap']==tap
            elif mode in ('drop','carry'):
                assert sorted(result['order'])==list(range(27))
                if n==31:
                    assert invariant(result['order'])==invariant(tree)
                    assert result['work']['compatible']==1
            fits.append((result,duration))
    return paid,fits


class Reconstruction(unittest.TestCase):
    def test_flat(self):
        for f in (0,1):
            fixture('flat',None,f)

    def test_tap(self):
        for tap in range(1,27):
            fixture('tap',None,tap%2,tap)

    def test_tree(self):
        tree=list(range(27))
        for mode in ('carry','drop'):
            for k in (0,1,2,3):
                if k:
                    Random(82107+k).shuffle(tree)
                fixture(mode,tree,k%2)

    def test_predicates(self):
        order=list(range(27))
        for scale,scope in ((3,9),(1,3)):
            for i in range(1,27):
                for j in range(i+1,27):
                    for mode in ('carry','drop'):
                        targets=[(i,),(j,),(i,j)]
                        x=a.encode([(scale,0,v) for v in targets],mode=='carry')
                        r=a.decode(plant(mode,order,1,0,x),mode=='carry')
                        self.assertEqual(r[:3],[min(v)<scope for v in targets])


if __name__=='__main__':
    unittest.main()
