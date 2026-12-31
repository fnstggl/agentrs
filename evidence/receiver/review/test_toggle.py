"""Counterfactual voter checks on synthetic guards and boundary cases."""
import unittest
import numpy as np
if __package__:
    from . import toggle
    from .test_solver import s, universe, receiver, A, OTHER
else:
    import toggle
    from test_solver import s, universe, receiver, A, OTHER


class ToggleTest(unittest.TestCase):
    def test_threshold_order(self):
        v,c = [0]*s.ACTIONS,[0]*s.ACTIONS
        v[:6] = [3,4,5,6,6,5]
        c[:6] = [10,2,1,3,3,1]
        self.assertEqual(toggle._choose(v,c,10,set()),(3,5))
        self.assertEqual(toggle._choose(v,c,10,{3}),(4,4))
        c[5] = 3
        self.assertEqual(toggle._choose(v,c,10,set()),(5,5))
        self.assertEqual(toggle._choose(v,c,10,set(range(1,6))),(0,0))

    def test_conditional_toggle(self):
        p=toggle.Posterior()
        for w in s.OPEN:
            p.append(w,0)
        all_d = universe()
        raw_a = np.array([receiver(s.probe(i),'latch',A,OTHER) for i in range(256)],bool)
        # Seven negative probes identify this A among all legal matchings.
        probes = [0,31,248,38,193,76,18]
        for i in probes:
            p.append(s.probe(i),1)
        candidates = all_d[~all_d[:,probes].any(1)]
        np.testing.assert_array_equal(candidates,raw_a[None,:])
        # The next reply is positive. It removes the linear control and
        # distinguishes Latch from Recheck on these chosen guards.
        w=s.probe(1409)
        self.assertEqual(receiver(w,'latch',A,OTHER),1)
        self.assertEqual(receiver(w,'recheck',A,OTHER),0)
        p.append(w,0)
        x,z=36,33
        self.assertFalse(raw_a[x])
        self.assertTrue(raw_a[z])
        latch = all_d[all_d[:,x]]
        recheck = all_d[all_d[:,x]&all_d[:,z]]
        self.assertGreater(len(latch),len(recheck))
        st,v,c = toggle._masses(p.data)
        self.assertEqual(st['by_mode'],[len(latch),len(recheck)])
        # Test every action by summing over candidate D occurrences. Keep
        # Latch rows even if their toggled model failed the paid observation.
        joint = np.vstack((latch,recheck))
        expected = np.zeros(s.ACTIONS,np.int64)
        for block in range(8):
            h = joint[:,block*32:(block+1)*32].astype(np.int64)
            m = raw_a[block*32:(block+1)*32]
            changes = (h.T @ (1-h)) * np.outer(~m,m)
            k=256+block*1024
            expected[k:k+1024]=changes.flatten()
        np.testing.assert_array_equal(expected,c)
        self.assertEqual(c[1409],len(latch)-len(recheck))
        self.assertEqual(list(v),list(p._solve(1,1)[1]))
        chosen,info=p.propose()
        self.assertEqual(info['toggle_units'],c[info['action']])
        self.assertEqual(info['one_units'],len(joint)-v[info['action']])
        self.assertEqual(chosen,s.probe(info['action']))

    def test_fallback_and_boundary(self):
        base,alt=s.Posterior(),toggle.Posterior()
        for w in s.OPEN:
            for p in (base,alt):
                p.append(w,1)
        first,info=alt.propose()
        self.assertTrue(info['fallback'])
        self.assertEqual(first,base.propose()[0])
        for _ in range(14):
            w,t=alt.propose()
            self.assertIn('toggle_units',t)
            for p in (base,alt):
                p.append(w,receiver(w,'latch',A,OTHER))
        w,t=alt.propose()
        x,r=base.propose()
        for z in [r,t]:
            z.pop('cpu_ns')
        self.assertEqual((w,t),(x,r))
        route=toggle.Posterior()
        for q,b in zip(s.OPEN,(0,1)):
            route.append(q,b)
        _,t=route.propose()
        self.assertEqual((t['toggle_units'],t['eligible_queries'],t['fallback']),(0,0,True))


if __name__=='__main__':
    unittest.main()
