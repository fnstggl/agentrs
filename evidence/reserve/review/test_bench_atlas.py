"""Separate synthetic checks of gain propagation, ambiguity and corruption detection."""
import random
import unittest

if __package__:
    from . import atlas_support as a
else:
    import atlas_support as a
h=a.h


class TestSupport(unittest.TestCase):
    def test_admission_counts(self):
        # Under this orientation the shape of the first saturated edge
        # is known, while the two initial vertices can still be swapped.
        pairs=[(0,1),(0,2),(2,3),(1,4),(3,5),(5,6),(0,7)]
        pairs.extend(p for p in h.PAIRS if p not in pairs)
        m=h.model('fill',pairs[:24])
        t=a.Template()
        for _ in range(24):
            phase,w=t.offer()
            if phase==2:
                break
            t.ingest(phase,w,h.play(w,m))
            self.assertTrue(all(pair in t.domains[j] for j,pair in enumerate(m[1],1)))
        self.assertGreater(t.tests,0)
        broken=a.Template()
        p,w=broken.offer()
        with self.assertRaises(ValueError):
            broken.ingest(p,w,[0,1]+[0]*12)

    def test_ambiguity_and_alarm(self):
        rng=random.Random(491730)
        pairs=[(0,1),(1,2)]
        pairs+=rng.sample([p for p in h.PAIRS if p not in pairs+[(2,3)]],22)
        t=a.Template()
        t.domains={j:{p} for j,p in enumerate(pairs,1)}
        t.domains[2].update([(0,1),(2,3)])
        x=list(h.OPEN)
        m=h.model('fill',pairs)
        y=[h.play(w,m) for w in x]
        kept,stats=a.exhaustive(t,x,y)
        self.assertEqual(stats,dict(cartesian=3,injections=2,feasible=2))
        self.assertEqual(len(set(map(a.behavior,kept))),2)
        w=[1,1,2,2]+[0]*10
        prices=dict(fits=2,retained=2,exact=2,invert=1,p=[0,0,0,.5]+[1]*10)
        a.confirm(kept,prices,m,w)
        prices['p'][3]=.3
        with self.assertRaises(ValueError):
            a.confirm(kept,prices,m,w)
        self.assertEqual(a.exhaustive(t,x+[w],y+[h.play(w,m)])[0],[m])
        self.assertEqual(a.medoid(kept,m)['ties'],2)

    def test_pool_key_is_finer(self):
        # Swapping anonymous bench names can change sorted-pair traversal order.
        m=h.model('fill',h.PAIRS[:24])
        rename={0:9,9:0}
        z=h.model('fill',[sorted(rename.get(b,b) for b in p) for p in m[1]])
        self.assertNotEqual(a.pool_key(m),a.pool_key(z))
        self.assertEqual(a.behavior(m),a.behavior(z))
        self.assertIsNone(h.witness(m,z))


if __name__=='__main__':
    unittest.main()
