"""Checks on invented fixtures without experimental labels or keys."""
import unittest
from itertools import product
from random import Random
import numpy as np
from runoff import host
if __package__:
    from . import flood as f, flood_bound as b
else:
    import flood as f
    import flood_bound as b


class FloodTests(unittest.TestCase):
    def test_noiseless(self):
        self.assertEqual(len(b.frequency()),75)
        self.assertEqual(b.powers(),[7,8,9,10,11,12])
        rng=Random(702811)
        for kind in host.KINDS:
            for _ in range(12):
                sites=rng.sample(range(8),8)
                pairs=sorted(sites[i:i+2] for i in range(0,8,2))
                caps=[rng.randint(2,6) for i in sites]
                g=rng.uniform(.85,1.15)*{'Keep':1,'Flip':-1}.get(kind,rng.choice((-1,1)))
                truth=kind,caps,pairs,g
                estimated,tape=b.unique(lambda w:host.detail(truth,w)[1])
                self.assertLessEqual(len(tape),16)
                self.assertEqual(tape[:2],f.OPEN)
                self.assertEqual(estimated[0],kind)
                self.assertAlmostEqual(estimated[3],g)
                if kind in f.STRUCT:
                    self.assertEqual(estimated[1:3],truth[1:3])

    def test_table(self):
        graph,design,t,refs=f.library()
        rng=np.random.default_rng(617222)
        words=f.synthetic(299401,192)
        self.assertEqual(len(graph),3360)
        self.assertEqual(len(design),1068)
        for idx in (0,74,1679,1680,1754,3359):
            q=25*graph[idx]+rng.integers(25,size=4)
            spec=(*f.unpack(q),1.)
            for w,data in ((design,t),(words,refs)):
                checks=[host.detail(spec,x)[1] for x in w]
                self.assertEqual(f.counts(data,q[None,:])[0].tolist(),checks)
            for proposed in f.change(np.tile(q,(50,1)),rng):
                k,c,p=f.unpack(proposed)
                self.assertEqual(c,spec[1])
                self.assertEqual(sorted(sum(p,[])),list(range(8)))
                self.assertEqual(len({z//1600 for z in proposed}),1)

    def test_conditioning(self):
        graph,*_=f.library()
        y=np.array([.3,1.4,31.,28.,29.,27.,37.,39.,41.,40.])
        prior,edge,_=f.init(y,graph)
        for h in (0,23,47):
            g=f.GRID[h]
            for t in (0,1680):
                k='Transit' if t==1680 else 'Direct'
                for source,sink in zip(range(4),range(4,8)):
                    for a,c in product(range(2,7),repeat=2):
                        cap=[3]*8
                        cap[source]=a
                        cap[sink]=c
                        spec=k,cap,[[i,i+4] for i in range(4)],g
                        err=sum((y[2+j]-host.detail(spec,f.SOLO[j])[1])**2 for j in (source,sink))
                        self.assertAlmostEqual(edge[graph[t,source],h,5*(a-2)+c-2],np.exp(-err/3.125))
        expected=np.log(edge.mean(axis=2))[graph].sum(axis=1)
        np.testing.assert_allclose(prior,np.exp(expected-expected.max()),rtol=1e-12)

    def test_repeated_and_nonanticipating(self):
        system='Transit',[6,2,3,4,3,3,4,6],[[3,4],[5,1],[0,6],[2,7]],-.91
        def one(change):
            n=0
            def port(w):
                nonlocal n
                n+=1
                return host.detail(system,w)[1]+(change if n>16 else 0.)
            result=f.run(port)
            self.assertEqual(n,32)
            self.assertTrue(all(1<=len(w)<=6 for w in result['x']))
            return result
        x=one(0.)
        y=one(1.2)
        self.assertEqual(x['x'][:16],y['x'][:16])
        self.assertEqual(x['choices']['16'],y['choices']['16'])
        self.assertNotEqual(x['y'][16:],y['y'][16:])


if __name__=='__main__':
    unittest.main()
