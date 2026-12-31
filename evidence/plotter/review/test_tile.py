"""Independent finite checks for the abstract calibration construction."""
from itertools import permutations
from random import Random
from fractions import Fraction
import unittest
if __package__:
    from . import tile as s,coupling
else:
    import tile as s,coupling


class Tile(unittest.TestCase):
    def test_short(self):
        r=Random(435109)
        for n in range(1,14):
            for distinct in range(1,n+1):
                for _ in range(12):
                    keys=list(range(distinct))
                    w=keys+r.choices(keys,k=n-distinct)
                    r.shuffle(w)
                    layout=s.avoid(w)
                    self.assertEqual(len(set(layout.values())),len(keys))
                    x=[layout[i] for i in w]
                    self.assertEqual(s.contact(x,False),s.contact(x,True))
        for v in s.ALPHABET:
            self.assertEqual(s.contact([v]*14,0)[-1],1)
            self.assertEqual(s.contact([v]*14,1)[-1],0)
            u=next(k for k in s.ALPHABET if s.add(v,k)==0)
            self.assertEqual(s.contact([v,u]*2,0),(0,1,1,1))
            self.assertEqual(s.contact([v,u]*2,1),(0,1,1,0))

    def test_action(self):
        images=set()
        words=[(1,7,48,1,7,48),(7,42)*4]
        for x,y in permutations(s.ALPHABET,2):
            if (x//7*(y%7)-y//7*(x%7))%7:
                image=s.basis_image(x,y)
                self.assertEqual(sorted(image),list(range(49)))
                images.add(tuple(image))
                for w in words:
                    for t in (0,1):
                        self.assertEqual(s.contact([image[v] for v in w],t),s.contact(w,t))
        self.assertEqual(len(images),2016)

    def test_addition(self):
        for a,b in permutations(s.ALPHABET,2):
            v=s.add(a,b)
            if v==0:
                self.assertEqual(s.contact([a,b],0),(0,1))
                continue
            c=next(j for j in s.ALPHABET if s.add(v,j)==0)
            self.assertEqual(s.contact([a,b,c],0),(0,0,1))
            self.assertEqual(s.contact([a,b,c],1),(0,0,1))

    def test_constructive(self):
        r=Random(832940143)
        self.assertEqual(sum(s.check_basis().values()),17544)
        for t in (0,1):
            book=s.pairbook(t)
            self.assertEqual(len(book),2070)
            for fixed in range(1,7):
                layout=list(s.ALPHABET)
                r.shuffle(layout)
                first=layout[0]
                line=[v for v in layout if (v//7*first-first//7*v)%7==0]
                off=[v for v in layout if v not in line]
                layout=line[:fixed]+off+line[fixed:]
                ans=coupling.both(s.BASIS,layout)[t]
                mode,j=s.decode_basis([int(v) for v in f'{ans:032b}'])
                self.assertEqual((mode,j),(t,fixed))
                result={0:7,j:1}
                remaining=[i for i in range(48) if i not in result]
                for u,v in zip(remaining[::2],remaining[1::2]):
                    key=dict(X=0,Y=j,A=u,B=v)
                    raw=coupling.both([key[q] for q in s.PATTERNS[t]],layout)[t]
                    result[u],result[v]=book[tuple(int(c) for c in f'{raw:032b}')]
                image=s.basis_image(layout[0],layout[j])
                self.assertEqual([image[result[i]] for i in range(48)],layout)

    def test_floor(self):
        for mode in (False,True):
            self.assertEqual(s.lag_floor(mode,0,2),Fraction(34,35*48*2))
            self.assertEqual(s.lag_floor(mode,1,2),0)
            a,b=(s.lag_floor(mode,k) for k in (1,2))
            self.assertGreater(a,b)
            self.assertGreater(b,Fraction(14,100))


if __name__=='__main__':
    unittest.main()
