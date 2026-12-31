"""Synthetic fixture checks, including a rational posterior on three sites."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations,product
from os import environ
from random import Random
import unittest

if __package__:
    from . import beacon_info as law, online_risk as live, risk_support as bounds
else:
    import beacon_info as law, online_risk as live, risk_support as bounds


def triad_probability():
    # Any one edge has probability 2/9, each specific two-edge path 1/36.
    # Triangles cannot occur. Induced triads suffice if only three sites occur.
    edges=((0,1),(1,2),(0,2))
    for n,mass in enumerate((15,6,1)):
        for graph in combinations(edges,n):
            yield set(graph),mass*(law.N//36)


def feature(history,query,graph,vote):
    x=(query%32)//2
    neighbors={a+b-x for a,b in graph if x in (a,b)}
    known=[]
    for item in reversed(history):
        u=(item%32)//2
        if u in neighbors:
            known.append(1 if item>=32 else -1)
            neighbors.remove(u)
    if not known or (vote and len(known)<2):
        return 0
    return (1 if query%2 else -1)*known[0]*(known[1] if vote else 1)


def factor(code,f):
    return F(2+f*(1 if code>=32 else -1),2)


def rational(mode,buy,goal,cap):
    priors=[]
    for pattern,n in triad_probability():
        w=F(1)
        for i in range(12*cap):
            f=feature(buy[(i//12)*12:i],buy[i],pattern,mode)
            w*=factor(buy[i],f)
        priors.append([pattern,n,w,w])
    Z=sum(w*n for _,n,w,_ in priors)
    out=[max(w for _,_,w,_ in priors)/Z,sum(n*w*w for _,n,w,_ in priors)/Z**2]
    for i,c in enumerate(goal):
        values=[feature(goal[:i],c,e[0],mode) for e in priors]
        for j in (2,3):
            mass=[e[1]*e[j] for e in priors]
            out.extend(sum(w*f**p for w,f in zip(mass,values))/sum(mass) for p in (1,2))
        for v,entry in zip(values,priors):
            entry[-1]*=factor(c,v)
    return list(map(float,out))


def native_tests(lib):
    r=Random(167510411)
    # No study words. First two resets remain compulsory.
    def codes(n):
        return [r.randrange(6)+32*r.randrange(2) for _ in range(n)]
    for vote,cap in product((0,1),(16,32)):
        for repetitive in (True,False):
            buy=[1]*12+[3]*12+([5]*360 if repetitive else codes(360))
            goal=codes(24)
            received=live.posterior(lib,vote,buy,goal,cap)
            exact=rational(vote,buy,goal,cap)
            if max(abs(a-b) for a,b in zip(received,exact,strict=True))>2e-10:
                raise ArithmeticError('triad posterior')
            cut=13
            alternate=goal[:cut]+[z^32 for z in goal[cut:]]
            again=live.posterior(lib,vote,buy,alternate,cap)
            if received[:2+4*(cut+1)]!=again[:2+4*(cut+1)]:
                raise ArithmeticError('self-feeding forecast')
            if cap==16:
                buy[192:]=codes(192)
                if live.posterior(lib,vote,buy,goal,cap)!=received:
                    raise ArithmeticError('later answers')


class BeaconMath(unittest.TestCase):
    def test_witnesses(self):
        # 0 is adjacent to 1 and 9. Positive orientation and polarity.
        order=list(range(10))
        recent=live.generate(order,[3,19,1],[3,0,1],0)
        agreement=live.generate(order,[3,19,1],[3,0,1],1)
        self.assertEqual(recent,[3,51,33])
        self.assertEqual(agreement,[3,51,1])
        self.assertEqual(live.generate(order,[1]*12,[2]*12,0),[1]*12)

    def test_activations(self):
        for mode in (0,1):
            counts=Counter()
            for s in product(range(10),repeat=4):
                n=0
                for t,x in enumerate(s):
                    k=len(set(s[:t])&{(x-1)%10,(x+1)%10})
                    n+=k>=mode+1
                counts[n]+=1
            self.assertEqual([counts[j] for j in range(max(counts)+1)],law.activity(mode,4))

    def test_gram(self):
        # All three-poll histories, with signs independent and fair.
        sums=Counter()
        for prior in product(tuple(product(range(10),(-1,1))),repeat=3):
            before=dict(prior)
            def latest(a,b):
                return next((s for x,s in reversed(prior) if x in (a,b)),0)
            u=latest(0,1)
            v=before.get(0,0)*before.get(1,0)
            sums['recent']+=u*u
            sums['agree']+=v*v
            sums['overlap']+=u*latest(1,2)
            sums['orthogonal']+=u*v
            sums['distinct']+=v*before.get(0,0)*before.get(2,0)
        norms=[4*a-3*b for a,b in zip(law.decays(4),law.decays(3))]
        self.assertEqual([F(sums[k],20**3) for k in ('recent','agree','overlap')],norms)
        self.assertEqual([sums[k] for k in ('orthogonal','distinct')],[0,0])

    def test_ranking(self):
        scores=Counter({F(1):1,F(1,2):1})
        self.assertEqual(law.upper([1],scores,2),(F(1,2),F(3,4)))
        self.assertEqual(law.upper([0,1],scores,2),(F(3,4),F(7,8)))
        self.assertEqual(law.upper([0,0,1],scores,2),(F(3,4),F(7,8)))

    def test_neutral(self):
        for f in (-.5,.5,0):
            self.assertEqual(live.choose(f),0)
        self.assertEqual(live.choose(.51),1)
        self.assertEqual(live.choose(-.51),-1)

    def test_gain_support(self):
        for t in range(5):
            b=bounds.limit(t+1,False)
            r=3**t
            for a,n,c in product(range(4),repeat=3):
                w=a+n+c
                if not w:
                    continue
                m=F(c-a,w)
                old=live.choose(m)
                for i,j,k in product((1,r),repeat=3):
                    v=F(k*c-i*a,k*c+i*a+j*n)
                    gain=((old-v)**2-(live.choose(v)-v)**2)/4
                    self.assertLessEqual(gain,b)

    @unittest.skipUnless(environ.get('BEACON_ONLINE'),'compiled enumerator required')
    def test_dynamic_program(self):
        native_tests(live.library(environ['BEACON_ONLINE']))


if __name__=='__main__':
    unittest.main()
