"""Oracle, update semantics, relabeling, schedule and counting fixtures."""
from fractions import Fraction
from itertools import permutations
from random import Random
import unittest
if __package__:
    from . import identity as c, unseen
else:
    import identity as c, unseen


def dense(script,promote):
    edges=set()
    out=[]
    for a,b in script:
        hit=(b,a) in edges
        out.append(int(hit))
        if hit and not promote:
            continue
        if hit:
            edges={(x,y) for x,y in edges if y!=a}
        edges.add((a,b))
        for v in range(6):
            edges|={(x,y) for x in range(6) for y in range(6)
                    if (x,v) in edges and (v,y) in edges}
        if any(x==y for x,y in edges):
            raise ValueError('loop')
    return tuple(out)


def equivalent(old,new,mode):
    for pi in permutations(range(6)):
        if tuple((pi[i],pi[j]) for i,j in old)==new:
            return True
        if not mode and tuple((pi[j],pi[i]) for i,j in old)==new:
            return True
    return False


class Identification(unittest.TestCase):
    def test_closure(self):
        r=Random(172693855)
        for mode in (False,True):
            for _ in range(80):
                script=r.choices(c.EDGES,k=36)
                bits=dense(script,mode)
                integer=sum(y<<i for i,y in enumerate(reversed(bits)))
                self.assertEqual(c.run(script,mode),integer)
                self.assertEqual(unseen.forecasts(script,mode),integer)
        self.assertEqual(dense([(0,1),(1,2),(1,0),(2,0)],True),(0,0,1,1))

    def test_inverse(self):
        r=Random(396720023)
        for mode in (False,True):
            for _ in range(6):
                table=list(c.EDGES)
                r.shuffle(table)
                calls=[]
                def ask(word):
                    calls.append(word)
                    return c.run([table[i] for i in word],mode)&1
                mapping,p=c.canonical(ask)
                self.assertEqual(p,mode)
                self.assertTrue(equivalent(table,mapping,mode))
                self.assertLessEqual(len(calls),5687)
                self.assertLessEqual(max(map(len,calls)),4)

    def test_timing(self):
        rows=c.timing_blocks(12)+c.timing_blocks(14)
        self.assertEqual(len(rows),30)
        self.assertTrue(all(sum(row)<=24 for row in rows))
        # For every possible first conflicting position, realize it
        # by arranging a forward prefix then reversing its first edge.
        forward=[(a,b) for a,b in c.EDGES if a<b]
        for k in range(1,16):
            mapping=forward[:k]+[(1,0)]+forward[k:]
            totals=[0,0]
            for i,row in enumerate(rows):
                w=[mapping[j] for j,n in enumerate(row) for _ in range(n)]
                for mode in (False,True):
                    y=dense(w,mode)
                    for t in range(1,len(w)):
                        if w[t]==w[t-1]:
                            if mode:
                                self.assertEqual(y[t],0)
                            elif w[t]==mapping[k]:
                                self.assertEqual(y[t],1)
                                totals[i>=14]+=1
            self.assertEqual(totals,[12,14])

    def test_duality(self):
        t=((2,0),(1,0),(0,1),(0,2))
        dual=tuple((j,i) for i,j in t)
        self.assertEqual(dense(t,True),(0,0,1,0))
        self.assertEqual(dense(dual,True),(0,0,1,1))
        self.assertEqual(dense(t,False),dense(dual,False))
        counts,d=c.transpose_distance()
        self.assertEqual(sum(counts.values()),2400)
        self.assertEqual(d,Fraction(10621,3600000))

    def test_channel(self):
        self.assertEqual(c.sphere_error(2,1)[1],Fraction(1,10))
        self.assertEqual(c.sphere_error(2,3)[1],Fraction(28,1000))
        self.assertEqual(c.sphere_error(4,1)[1],Fraction(55,100))
        self.assertEqual(c.sphere_error(1,3)[1],0)


if __name__=='__main__':
    unittest.main()
