"""Synthetic and exhaustive checks of the projection and orientation identities."""
from collections import Counter
import json
from random import Random
import unittest

import numpy as np
if __package__:
    from . import quotient as q
else:
    import quotient as q


STAMP=[3,5,2,36,12,32,25,62,16,11,43,40,4,17,8,18,30]


def apply(t,x):
    return ((t//8+x//8)%8)*8+(t+x)%8


def actual(tile,word,coat):
    d=Counter(apply(t,p) for t in word for p in tile)
    return sum(min(coat,v) for v in d.values())


def orbit(bits):
    return min(sum(1<<apply(i,t) for i in range(64) if bits>>i&1) for t in range(64))


class TestQuotient(unittest.TestCase):
    def test_meter(self):
        calibrated=set()
        for a,b in q.PROFILES:
            y,z,w=[q.meter(a,b,v) for v in (17,34,102)]
            self.assertNotIn((y,z),calibrated)
            calibrated.add((y,z))
            self.assertGreater(w,110)
            self.assertLessEqual(z,110)
            for m in range(17,103):
                self.assertEqual(q.undo(a,b,q.meter(a,b,m)),m)
            self.assertEqual(q.detect([[0],[0,0],[0,32]*3],[y,z,w])[0],'Keep')
            self.assertEqual(q.detect([[0],[0,0],[0,32]*3],[y,y,w])[0],'Offset')

    def test_reflection(self):
        other=[(-(t//8)%8)*8+(-t)%8 for t in STAMP]
        for t in range(64):
            for k in (1,2):
                w=[0,t]*k
                self.assertEqual(actual(STAMP,w,k),actual(other,w,k))
        for k,r in [(1,[38,37]),(2,[50,51])]:
            self.assertEqual([actual(p,[0,1,4],k) for p in (STAMP,other)],r)
        disjoint=list(range(0,34,2))
        self.assertEqual([actual(disjoint,[0,1],k) for k in (1,2)],[34,34])

    def test_triple_mean(self):
        z=sum(actual(STAMP,[0,t,u],1)-17 for t in range(64) for u in range(64))
        self.assertEqual(z,47*(4096-47**2))
        self.assertGreater(z,4096*14)

    def test_basis_and_margins(self):
        rng=Random(757121)
        for h in q.HALVES:
            self.assertEqual([q.unproject(q.project(i,h),h) for i in range(64)],list(range(64)))
            for t in range(64):
                for v in range(64):
                    self.assertEqual(q.project(apply(t,v),h),apply(q.project(t,h),q.project(v,h)))
            for _ in range(3):
                tile=rng.sample(range(64),17)
                positions=[q.unproject(t,h) for t in tile]
                full=sum(1<<t for t in positions)
                a=set(t%32 for t in positions if t<32)
                b=set(t%32 for t in positions if t>=32)
                o,d=a|b,a&b
                key=sum(1<<t for t in o)+sum(1<<(32+t) for t in d)
                pairs=q.PROBES
                lines=[q.paired(h,*p) for p in pairs]
                for k in (1,2):
                    expected=[actual(tile,w,k) for w in lines]
                    self.assertEqual(q.predicted(k,[key],pairs,Counter(),True)[:,0].tolist(),expected)
                    rnglines=[rng.choices(range(64),k=i) for i in range(1,13)]
                    result=q.predicted(k,[full],[q.shaped(w,h) for w in rnglines],Counter())
                    self.assertEqual(result[:,0].tolist(),[actual(tile,w,k) for w in rnglines])
                for t in range(32):
                    overlap=sum(apply(p,t)%32 in o for p in positions)
                    self.assertEqual(actual(tile,q.paired(h,0,t),2),4*len(o)+34-2*overlap)

    def test_fibers(self):
        for n in range(9,18):
            mask=(1<<n)-1
            for coat in (1,2):
                key=mask if coat==1 else mask|(((1<<(17-n))-1)<<32)
                expanded=q.expand(n,coat,key,Counter())
                self.assertEqual(len(expanded),q.volume(n,coat))
                self.assertEqual(len(np.unique(expanded)),len(expanded))
                for z in expanded[::max(1,len(expanded)//31)].tolist():
                    self.assertEqual(z.bit_count(),17)
                    self.assertEqual((z|(z>>32))&0xffffffff,mask)
                    if coat==2:
                        self.assertEqual(z&(z>>32),key>>32)

    def test_periodic_projection(self):
        key=31|(31<<16)
        rows=q.expand(10,1,key,Counter())
        filtered=q.orbit_filter(rows,key,1,Counter())
        labels=set(map(orbit,rows.tolist()))
        self.assertEqual(len(labels),240)
        self.assertEqual(len(filtered),len(labels))
        self.assertEqual(set(map(orbit,filtered.tolist())),labels)

    def test_roundtrip(self):
        for law,k in [('Single',1),('Double',2)]:
            def report(w):
                return -(8+(19*actual(STAMP,w,k)+4)//8)
            x=[[0],[0,0]]
            y=list(map(report,x))
            buyer=q.Buyer()
            while len(x)<32:
                w,work=buyer.buy_with_stats(x,y)
                if len(x)==16:
                    self.assertEqual(w,q.buy(x,y))
                    json.dumps(q.solve_with_stats(x,y))
                self.assertTrue(len(w) in range(1,7))
                x.append(w)
                y.append(report(w))
            (mode,tile),work=q.solve_with_stats(x,y)
            self.assertEqual(mode,law)
            self.assertTrue(work['hypotheses_complete'])
            self.assertEqual(work['bank_records'],1)
            self.assertEqual(orbit(sum(1<<i for i in tile)),orbit(sum(1<<i for i in STAMP)))
            with self.assertRaises(ValueError):
                q.buy(x,y)


if __name__=='__main__':
    unittest.main()
