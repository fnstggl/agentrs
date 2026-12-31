"""Finite shape, signature, decision bound, and reduced-space checks."""
import itertools
import unittest
import numpy as np
if __package__:
    from . import ability as A
else:
    import ability as A


def direct(seq,rule):
    page=[]
    out=[]
    for c,h in seq:
        before=sum(v for k,v in page)
        if page and page[0 if rule else -1][0]!=c:
            h+=4
            gap=4
        else:
            gap=0
        out.append(int(before+h>12))
        if out[-1]:
            page=[]
            h-=gap
        page.append((c,h))
    return tuple(out)


class Checks(unittest.TestCase):
    def test_orbits(self):
        q=A.shape_certificate()
        self.assertEqual((q['different_sets'],q['largest'],q['height_words']),(823,20,262144))
        for h in A.SHAPES:
            for rule in (False,True):
                observed=set()
                for p in itertools.product((0,1),repeat=6):
                    b=direct(list(zip(p,h)),rule)
                    observed.add(sum(v<<j for j,v in enumerate(b[::-1])))
                self.assertEqual(sorted(observed),A.reports(h))

    def test_law_and_comparisons(self):
        for v in itertools.product(range(3),repeat=6):
            x=list(zip(v,A.ALTERNATE))
            bits=direct(x,0)
            self.assertEqual(direct(x,1),bits)
            for j in range(1,6):
                self.assertEqual(bits[j],(j in (3,5) and not bits[j-1]) or v[j-1]!=v[j])
        self.assertNotEqual(direct([(0,1),(1,1),(1,3)],0),direct([(0,1),(1,1),(1,3)],1))
        probe=A.two_style()
        self.assertEqual(min(probe['balanced'][0]),3)
        self.assertEqual(probe['mode'][0][-1],4)
        _,x=probe['balanced']
        words=[direct([(0,h)for _,h in x],0),direct(x,0),direct(x,1)]
        self.assertEqual([''.join(map(str,w))for w in words],['001001','010010','010101'])

    def test_rounding(self):
        for r in (1,7,12):
            for a,b in itertools.product(range(1,12),repeat=2):
                v=A.ceil_log(a,b,r)
                u=a**r*2**(6*r)
                self.assertLess(b**r*2**(6*r+v-1),u)
                self.assertLessEqual(u,b**r*2**(6*r+v))
            for d in range(0,9*r):
                z=1000-A.terminal(d,r,1000)
                self.assertLessEqual((z**r)<<d,1000**r)
                self.assertGreater(((z+1)**r)<<d,1000**r)
        self.assertLess(A.envelope(14,64)['unknown_rule']['upper'],.753)
        self.assertAlmostEqual(A.sphere(0,2)['error_at_least'],.5)

    def test_partition(self):
        p=A.partitions()
        self.assertEqual(len(set(map(tuple,p.tolist()))),15400)
        x=np.array([np.arange(6)*8+np.arange(6)])
        a=A.label(x,p[:3])
        for i,layout in enumerate(p[:3].tolist()):
            for law in range(2):
                self.assertEqual(a[law,i,0].tolist(),list(direct([(layout[j],j+1)for j in range(6)],law)))

    def test_quality(self):
        self.assertEqual(A.paired_accuracy((False,False),False,False),1)
        self.assertEqual(A.paired_accuracy((True,True),False,True),1)
        self.assertGreater(A.gap_bound(.791)['minimum_loss'],0)


if __name__=='__main__':
    unittest.main()
