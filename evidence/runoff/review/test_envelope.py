"""Independent finite-law checks of the runoff challenger on synthetic inputs."""
from itertools import product
from random import Random
import unittest

import numpy as np
if __package__:
    from . import envelope as solver
else:
    import envelope as solver


def collected(kind,c,p,w):
    source=dict(p)
    water=[0]*8
    pending=[0]*8
    value=0
    for t in w:
        lane=t//18
        amount=(t%18)//2
        if kind in ('Keep','Flip'):
            value+=amount
            continue
        water=[max(0,q-(t&1))+z for q,z in zip(water,pending)]
        pending=[0]*8
        water[lane]+=amount
        for a,b in p:
            excess=max(0,water[a]-c[a])
            water[a]-=excess
            if kind=='Direct':
                water[b]+=excess
            else:
                pending[b]=excess
        for i,q in enumerate(water):
            if i not in source:
                excess=max(0,q-(4 if kind=='Local' else c[i]))
                value+=excess
                water[i]-=excess
    return value


def one_inlet_support():
    # With one active inlet, its mate is uniform. Pair position is fair.
    # All other capacities and the remaining matching integrate out.
    yield 0.,('Keep',[],[]),2.
    yield 1.,('Local',[],[]),1.
    for k,law in enumerate(('Direct','Transit'),2):
        for z,a,b in product((False,True),range(2,7),range(2,7)):
            p=[[0,1] if z else [1,0],[2,3],[4,5],[6,7]]
            yield float(k),(law,[a,b]+[2]*6,p),1./50.


def reference(words,y):
    # Deterministic midpoint integration independent of the native envelope.
    q=.85+(np.arange(4096)+.5)*(.30/4096)
    gains=np.concatenate((-q,q))
    result=np.zeros(4)
    moments=np.zeros(2)
    best=np.full(4,np.inf)
    for k,model,prior in one_inlet_support():
        i=int(k)
        z=np.asarray([collected(*model,w) for w in words])
        weight=prior*np.exp(-np.square(gains[:,None]*z-y).sum(axis=1)/(2*1.25**2))
        result[i]+=weight.sum()
        moments[0]+=np.sum(weight*gains)
        moments[1]+=np.sum(weight*gains*gains)
        g=1. if not z.any() else float(z@y/(z@z))
        fit=np.copysign(np.clip(abs(g),.85,1.15),g)
        best[i]=min(best[i],np.square(fit*z-y).sum())
    return result/result.sum(),moments/result.sum(),best


class TestEnvelope(unittest.TestCase):
    def test_table(self):
        rng=Random(6500214)
        words=[[rng.randrange(144) for _ in range(k)] for k in range(1,15)]
        words.extend([[16,0,1,0,16,0],[16,17,18,19,17],[4,6,8,27,1]])
        values=solver.table(words)
        for k in (0,1):
            name=solver.NAMES[k]
            self.assertEqual(values[k+1].tolist(),[collected(name,[],[],w) for w in words])
        for d,u,v,a,b in product(range(2),range(8),range(8),range(2,7),range(2,7)):
            if u==v:
                continue
            c=[6]*8
            c[u],c[v]=a,b
            ident=3+d*1600+(8*u+v)*25+(a-2)*5+b-2
            name=solver.NAMES[2+d]
            expected=[]
            for word in words:
                restricted=[t if t//18 in (u,v) else t&1 for t in word]
                expected.append(collected(name,c,[[u,v]],restricted))
            self.assertEqual(values[ident].tolist(),expected)

    def test_marginal(self):
        words=[[4],[22],[16],[14,15],[15,9,13],[17,15,0,9,16],[15,1,16,1],[14,12,0,3]]
        observed=np.array([-.38,.47,1.53,8.86,11.14,20.86,10.22,6.52])
        expected,moments,best=reference(words,observed)
        data,bill=solver.infer(*solver.arrays(words,observed),12288)
        self.assertFalse(bill['sampling_cap'])
        self.assertEqual(bill['expanded_structures'],1312500000)
        np.testing.assert_allclose(bill['profile_sse'],best,atol=1e-8,rtol=0)
        observed_mass=np.bincount(data[4:,0].astype(int),minlength=4)/len(data[4:])
        self.assertTrue(np.max(np.abs(observed_mass-expected))<.025)
        g=data[4:,1]
        np.testing.assert_allclose([g.mean(),(g*g).mean()],moments,atol=.02,rtol=0)
        for v in data[4::211]:
            kind,c,p=solver.decode(v)
            if kind in ('Direct','Transit'):
                self.assertEqual(sorted(i for row in p for i in row),list(range(8)))
                self.assertTrue(all(2<=x<=6 for x in c))
            self.assertTrue(.85<=abs(v[1])<=1.15)

    def test_unidentified(self):
        x=[[0],[0,0]]
        y=[.1,-.4]
        data,info=solver.infer(*solver.arrays(x,y),8192)
        self.assertEqual(info['cells'],2*1680)
        self.assertEqual(info['aliases'],2*56*24)
        np.testing.assert_allclose(info['profile_sse'],[.17]*4,rtol=0,atol=1e-10)
        empirical=np.bincount(data[4:,0].astype(int),minlength=4)/8192
        np.testing.assert_allclose(empirical,[.4,.2,.2,.2],atol=.03,rtol=0)
        self.assertLess(abs(data[4:,1].mean()),.05)

    def test_profile_replay(self):
        rng=Random(52301034)
        x=[[4],[22]]+[[rng.randrange(144) for _ in range(4)] for _ in range(10)]
        m=('Transit',[5,4,4,2,6,2,3,4],[[4,1],[6,7],[0,3],[5,2]])
        y=np.asarray([-1.04*collected(*m,w)+rng.gauss(0,1.25) for w in x])
        data,bill=solver.infer(*solver.arrays(x,y),128)
        self.assertGreater(bill['bound_tests'],0)
        for v,r in zip(data[:4],bill['profile_sse']):
            p=solver.decode(v)
            z=[collected(*p,w) for w in x]
            self.assertAlmostEqual(float(np.square(v[1]*np.asarray(z)-y).sum()),r,places=7)
        keys=solver.indices(data)
        actual=solver.counts(solver.table(x),keys)
        for v,row in zip(data,actual):
            p=solver.decode(v)
            self.assertEqual(row.tolist(),[collected(*p,w) for w in x])

    def test_validation(self):
        for x,y in [([[1],[3]],[1.,float('nan')]),([[1],[144]],[1,2]),([[2],[]],[1,2])]:
            with self.assertRaises(ValueError):
                solver.solve(x,y)


if __name__=='__main__':
    unittest.main()
