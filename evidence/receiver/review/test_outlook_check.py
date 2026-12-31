"""Independent small differential tests for the audit binary and loss."""
from itertools import combinations
import os
from random import Random
import unittest
import numpy as np

if __package__:
    from . import outlook_check as audit
else:
    import outlook_check as audit


def tape(seed):
    cap=(1<<64)-1
    v=[seed]
    for j in range(1,312):
        v.append((6364136223846793005*(v[-1]^(v[-1]>>62))+j)&cap)
    for j in range(310):
        chunk=(v[j]>>31<<31)|(v[j+1]&0x7fffffff)
        x=v[j+156]^(chunk>>1)^((chunk&1)*0xb5026f5aa96619e9)
        v.append(x)
        x^=(x>>29)&0x5555555555555555
        x^=(x<<17)&0x71d67fffeda60000
        x^=(x<<37)&0xfff7eee000000000
        yield x^(x>>43)


def matrix():
    direct=np.arange(256)
    terms=[]
    order=(4,3,2,7,1,6,0,5)
    for i,a in enumerate(order):
        for first in (0,1):
            for b in order[i+1:]:
                for second in (0,1):
                    terms.append(({a,b},((direct>>a&1)==first)&((direct>>b&1)==second)))
    return np.array([x|y for (u,x),(v,y) in combinations(terms,2) if not u&v])


def rating(g,a,d,m,c):
    if c<256:
        return g[a,c]
    x,r=divmod(c-256,32)
    z=x//32*32+r
    other=r%8*32+(r&24)+x//32
    denied=g[d,x]&g[a,z]&((m==0)|g[d,z])
    return np.where(g[a,x],~g[a,other],denied)


class TestOutlook(unittest.TestCase):
    def test_small(self):
        r=Random(34189)
        seq=r.sample(range(256),14)
        rest=r.sample(range(256,8448),16)
        codes=seq[:6]+rest[:8]+seq[6:]+rest[8:]
        g=matrix()
        self.assertEqual(g.shape,(3360,256))
        truth=[int(rating(g,2178,1537,1,c)) for c in codes]
        bits=[1,1]+truth[:14]
        fn=audit.reader(os.environ['OUTLOOK_CHECK'])
        lock,picks,costs,pred=audit.forecast(fn,135,codes,bits)
        turned,p2,x2,y2=audit.forecast(fn,135,codes,[1-b for b in bits])
        self.assertEqual(lock,turned)
        for u,w in ((picks,p2),(costs,x2),(pred,y2)):
            np.testing.assert_array_equal(u,w)
        # Explicitly enumerate every D for every direct-compatible A.
        bins=[]
        counts=[0,0]
        for a in np.flatnonzero(np.all(g[:,codes[:6]]==truth[:6],axis=1)):
            for m in (0,1):
                ok=np.ones(3360,bool)
                for c,y in zip(codes[6:14],truth[6:14],strict=True):
                    ok&=rating(g,a,np.arange(3360),m,c)==y
                ids=np.flatnonzero(ok)
                if len(ids):
                    bins.append((m,a,ids))
                    counts[m]+=len(ids)
        self.assertEqual(counts,[lock['cost'][k] for k in ('latch','recheck')])
        n=sum(counts)
        ranks=(v%n for v in tape(18996350+135) if v>=2**64%n)
        for pick in picks:
            rank=next(ranks)
            for m,a,d in bins:
                if rank<len(d):
                    np.testing.assert_array_equal(pick,[m,a,d[rank]])
                    break
                rank-=len(d)
        m,a,d=picks.T
        expected=np.array([rating(g,a,d,m,c) for c in codes[14:]]).T
        np.testing.assert_array_equal(expected,pred)
        future=truth[14:]
        errors=audit.target(future,1,pred)
        np.testing.assert_array_equal(errors,audit.target([1-v for v in future],0,pred))
        self.assertTrue(np.all(errors!=audit.target([1-future[0]]+future[1:],1,pred)))
        offsets=list(tape(18896350))
        fields=np.zeros_like(costs)
        for x in range(256):
            first,second=g[a,x],g[d,x]
            choice=second|(m==0)
            fork=256+32*x
            q=np.array([first,second,~first&second,first&choice,~first&choice,m,
                        rating(g,a,d,m,fork+31-x%32),rating(g,a,d,m,fork+offsets[x]%32)]).T
            hits=q.sum(axis=0)
            fields+=np.where(q,64-hits,hits).astype(np.int32)
        np.testing.assert_array_equal(costs,fields)
        with self.assertRaises(ValueError):
            audit.forecast(fn,135,codes,[0]+bits[1:])

    def test_center(self):
        rng=np.random.default_rng(81359)
        data=rng.integers(0,10,(20,64,9))
        for den in (63,64):
            theta=np.linspace(-.8,1.,8)
            shifted=np.copy(data)
            shifted[:,:,8]+=np.arange(20)[:,None]
            a,g=audit.evaluate(data,theta,den,10)
            b,h=audit.evaluate(shifted,theta,den,10)
            self.assertAlmostEqual(a,b)
            np.testing.assert_allclose(g,h,atol=1e-13)
            self.assertAlmostEqual(float(sum(g)),0.)


if __name__=='__main__':
    unittest.main()
