import itertools
import unittest
from random import Random
import numpy as np
from lab.joints import build,execute,fit
from .interface import costs,history,validate
from . import host, infer
from .design import conflict, simple, proposals, fixed, pair


class Tests(unittest.TestCase):
    def test_design(self):
        for name in ('blind','coverage'):
            x = fixed(name)
            history(x,[1]*32)
            self.assertLessEqual(costs(x)['actions'],256)
        for w in proposals():
            validate(w)
        for w in [[88],[True],[-1],[8],[45],[0]*7,(0,1)]:
            with self.assertRaises(ValueError):
                validate(w)

    def test_semantics(self):
        words = proposals()[:80]
        for k in host.LAWS:
            env = host.world(14644,k)
            masks = ([9 if j==0 else 6 for j in env[1]] if k=='Mesh' else
                     [15^(1<<j) for j in env[2]] if k=='Stop' else [15]*5)
            expected = [int(host.fits(env,w)) for w in words]
            for mode in ('intact','sham'):
                vm = build(k=='Rewire',masks,mode)
                self.assertEqual(len(vm.ops),167)
                self.assertEqual(len(vm.initial),16)
                self.assertEqual(execute(vm.dump(),words).tolist(),expected)
                self.assertEqual([vm.run(w+[88])[-1] for w in words],expected)
            z = infer.design(infer.compile_bits([(k=='Rewire',masks)]),words)
            self.assertEqual(z[:,0].tolist(),expected)

    def test_separation(self):
        a = [conflict(k) for k in range(5)]
        t = infer.compile_bits(infer.CATALOG)
        z = infer.design(t,a)
        self.assertTrue(np.all(z[:,0]))
        self.assertFalse(np.any(z[:,2:34]))
        self.assertTrue(np.all(z[:,34:]))
        # Starting collisions survive any readout. Both references accept [].
        for k in (6,9,14,13,11,7):
            ref = build(False,[k]*5)
            bad = next(i for i in range(4) if not (k>>i)&1)
            q = [bad//2,2+bad%2,pair(0)]
            self.assertEqual(execute(ref.dump(),[[],q]).tolist(),[1,0])
            start = build(False,[15]*5)
            self.assertEqual(execute(start.dump(),[[],q]).tolist(),[1,1])

    def test_cut(self):
        x = [[0,2,pair(0)],[0,3,pair(0)],conflict(0)]
        a = [execute(build(False,[6]*5,e).dump(),x).tolist()
             for e in ('intact','cut','sham')]
        self.assertEqual(a[0],a[2])
        self.assertNotEqual(a[0],a[1])

    def test_head(self):
        r = Random(93)
        z = np.array(list(itertools.product((0,1),repeat=5))).T
        y = [r.getrandbits(1) for _ in range(5)]
        heads = infer.head_grid(z,y)
        for h,s in zip(heads,z.T):
            np.testing.assert_allclose(h,fit(s,y),atol=1e-14)
        self.assertNotEqual(fit([1,0],[1,0]).tolist(),fit([1,0,1],[1,0,1]).tolist())

    def test_no_padding_order_leak(self):
        p = build(False,[9,6,8,4,1]).dump()
        w = simple(2,1)
        a = execute(p,[w])
        self.assertEqual(a[0],execute(p,[[],w,[1]*10])[1])
        self.assertEqual(a[0],execute(p,[list(reversed(w))])[0])

    def test_rejection(self):
        before,x,excluded = host.goals(853,set())
        self.assertEqual(x,before)
        _,y,excluded = host.goals(853,{tuple(x[1]),tuple(x[129])})
        self.assertEqual(excluded,[1,129])
        self.assertEqual(len(set(map(tuple,y))),256)
        self.assertEqual([j for j in range(256) if x[j]!=y[j]],excluded)

    def test_prior(self):
        np.testing.assert_allclose(infer.PRIOR.sum(),1.)
        t = infer.compile_bits(infer.CATALOG)
        z = infer.design(t,[[],[0,1]])
        self.assertTrue(z[0].all())
        self.assertFalse(z[1].any())
        w = infer.posterior(z[:0],[])
        np.testing.assert_allclose(infer.forecast(z,w),[.5,.5],atol=1e-14)
        self.assertGreater(infer.forecast(z,infer.update(w,z[0],1))[0],.5)
