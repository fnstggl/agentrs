"""Finite counterexamples to incorrect guard, branch and collision implementations."""
import unittest
import numpy as np
if __package__:
    from . import late_inputs as i
else:
    import late_inputs as i


class TestLate(unittest.TestCase):
    def test_pair(self):
        # Outside the registered histories, exercise both modes and signs.
        for kind in ('Concurrent','Sequence'):
            for g in (742812,742813,742814,742815):
                (t,p,y),(v,q,z) = [i.experiment(g,kind,sw) for sw in (False,True)]
                self.assertEqual(t['x'],v['x'])
                self.assertEqual(t['y'][:24],v['y'][:24])
                self.assertEqual(t['tags'][:25],v['tags'][:25])
                self.assertNotEqual(t['tags'][25],v['tags'][25])
                self.assertEqual(np.flatnonzero(np.asarray(t['y'])!=v['y'])[0],195)
                self.assertTrue(np.array_equal(p,q))
                self.assertGreater(i.signed_floor(y,z),0)
                for key in i.BRANCHES:
                    if key!='actual':
                        self.assertEqual(dict(i.histories(t))[key],dict(i.histories(v))[key])

    def test_strict(self):
        target = np.zeros((2,8),int)
        q = target.copy()
        q[0,:] = 1
        for x,y,change in ((q,1-q,False),(q,1-target,True),(1-target,q,False)):
            rec = dict(old=i.a.readout(x,target),new=i.a.readout(y,target),change=change)
            self.assertEqual(i.decide(x,y,target,rec),change)
            self.assertEqual(rec['old']['flip'],int(x.sum()>8))
            with self.assertRaises(ValueError):
                i.decide(x,y,target,dict(rec,change=not change))

    def test_sign_limit(self):
        vec = (np.arange(8)[:,None]>>np.arange(3))&1
        for x in vec:
            for y in vec:
                empirical = min(int((x!=(v^b)).sum()+(y!=(v^c)).sum())
                                for v in vec for b in (0,1) for c in (0,1))
                self.assertEqual(i.signed_floor(x,y),empirical)

    def test_indices(self):
        replay = dict(i.histories(dict(x=list(range(32)),y=list(range(32)))))
        for j,(x,y) in replay.items():
            self.assertEqual((x,len(y)),(y,32))
            self.assertEqual(x[:16],list(range(16)))
            self.assertEqual(max(y),dict(actual=31,replay=15,neutral=15,withhold=23)[j])


if __name__=='__main__':
    unittest.main()
