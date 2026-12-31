"""Brute per-trajectory and posterior tests on synthetic reduced fixtures."""
from collections import Counter
from itertools import product
from math import prod
from os import environ
from random import Random
import unittest

if __package__:
    from . import queue_risk as post, queue_info as info
else:
    import queue_risk as post, queue_info as info


def trace(word,beta,undo):
    # A signed request expression, recomputed from the known visible path.
    stack=[]
    for code in word:
        c=[0]*14
        k=(code&31)//2
        d=2*(code%2)-1
        y=1 if code&32 else -1
        for i,(j,u) in enumerate(stack):
            c[j]+=u*d*(2 if not i else 1)
        z=sum(v*w for v,w in zip(beta,c))
        yield z,10+y*z,tuple(j for j in range(2,14) if c[j])
        if y>0:
            stack=[(k,d)]+stack[:2]
        elif undo:
            stack=stack[1:]


def likelihood(seq,beta,undo):
    return prod(f for i in range(0,len(seq),12)
                for _,f,_ in trace(seq[i:i+12],beta,undo))


def reference(undo,block,beta,paid,goal,n):
    bins=[[0]*17 for _ in range(24)]
    static=[[0]*17 for _ in range(24)]
    for gains in product(info.V,repeat=3):
        b=beta[:2]+list(gains)+beta[5:]
        start=w=likelihood(paid[:12*n],b,undo)
        for i,(z,f,hidden) in enumerate(trace(goal,b,undo)):
            if block or all(b[j]==beta[j] or j in hidden for j in (2,3,4)):
                bins[i][z+8]+=w
                static[i][z+8]+=start
            w*=f
    for a,b in zip(bins,static):
        loss=[sum(w*abs(i-j) for i,w in enumerate(a)) for j in range(17)]
        pri=[sum(w*abs(i-j) for i,w in enumerate(b)) for j in range(17)]
        opt=[i for i,w in enumerate(pri) if w==min(pri)]
        yield (min(loss)/sum(a)/16,max(a)/sum(a),[v/sum(a) for v in a],
               [(loss[j]-min(loss))/sum(a)/16 for j in opt])


class QueueMath(unittest.TestCase):
    def test_openings_and_undo(self):
        b=[0,2]+[1]*12
        for undo in (0,1):
            for j in (0,1):
                self.assertEqual([v for v,*_ in trace([j+32]*12,b,undo)],[0]*12)
            values=[v for v,*_ in trace([35,34,1,1],b,undo)]
            self.assertEqual(values,[0,-4,-2,4 if undo else -2])
            self.assertEqual([v for v,*_ in trace([35,33,33,33,1],b,undo)], [0,4,2,2,0])

    def test_homogeneous(self):
        for undo in (0,1):
            counts=Counter()
            for seq in product((5,37),repeat=12):
                counts[tuple(likelihood(seq,[0,2,g]+[1]*11,undo) for g in info.V)]+=1
            self.assertEqual(counts,info.rays(undo))

    def test_effective_prior(self):
        hist=info.profiles()
        self.assertEqual(sum(hist.values()),2*4**12)
        self.assertTrue(all(sum(p)==14 and p[2]==1 and hist[p[::-1]]==m
                            for p,m in hist.items()))

    @unittest.skipUnless(environ.get('QUEUE_LIB'),'build the native reader first')
    def test_posterior(self):
        lib=post.library(environ['QUEUE_LIB'])
        r=Random(3973056760)
        b=[0,-2,1,-1,2]+[-1]*9
        for undo,block in product((0,1),repeat=2):
            words=[[1]*12,[0]*12]
            for _ in range(30):
                if block:
                    k=r.randrange(5)
                    words.append([2*k+r.randrange(2) for _ in range(12)])
                else:
                    words.append([r.randrange(10) for _ in range(12)])
            paid=sum((post.generated(w,[r.randrange(20) for j in w],b,undo) for w in words),[])
            goal=[r.randrange(10)+32*r.randrange(2) for _ in range(24)]
            _,rows=post.evaluate(lib,undo,block,b,paid,goal)
            for j,n in enumerate((16,32)):
                for t,(loss,exact,law,opt) in enumerate(reference(undo,block,b,paid,goal,n)):
                    got=rows[24*j+t]
                    self.assertAlmostEqual(got[0],loss)
                    self.assertAlmostEqual(got[1],exact)
                    self.assertLess(min(abs(got[2]-q) for q in opt) if block else abs(got[2]),1e-10)
                    self.assertLess(max(abs(x-y) for x,y in zip(got[3:],law)),1e-10)
            flips=goal[:13]+[x^32 for x in goal[13:]]
            _,mut=post.evaluate(lib,undo,block,b,paid,flips)
            self.assertEqual(rows[:14],mut[:14])
            self.assertEqual(rows[24:38],mut[24:38])
            _,mut=post.evaluate(lib,undo,block,b,paid[:192]+[x^32 for x in paid[192:]],goal)
            self.assertEqual(rows[:24],mut[:24])


if __name__=='__main__':
    unittest.main()
