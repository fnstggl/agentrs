"""Independent synthetic recipient and intervention tests."""
import unittest
import numpy as np
if __package__:
    from . import read_reuse as r,read_guard as g
else:
    import read_reuse as r,read_guard as g


class Transfer(unittest.TestCase):
    def test_stripping(self):
        rows=[list(range(i,8))+list(range(i)) for i in range(6)]
        for mode in (0,1):
            for p in (rows,rows[::-1]):
                spec=[mode,p]
                raw=r.svc.represent(spec)
                arm=dict(raw=raw.decode(),bytes=len(raw),sha=r.digest(raw),spec=spec)
                self.assertEqual(r.strip(arm),r.HOLD if mode else r.TOP)
                arm['spec']=[1-mode,p]
                with self.assertRaisesRegex(ValueError,'code'):
                    r.strip(arm)

    def test_medoid(self):
        rng=np.random.default_rng(5831996)
        z=rng.integers(7,size=(13,8,8))
        measured=np.array([abs(z-u).sum() for u in z])
        np.testing.assert_array_equal(r.costs(z),measured)
        z[:]=0
        winner,ignored=r.choose(np.array([2,4]),z,r.HOLD)
        self.assertTrue(ignored)
        self.assertEqual(winner['index'],2)
        with self.assertRaisesRegex(ValueError,'message'):
            r.choose(np.array([1]),z,(0,2,1))

    def test_fourth(self):
        sample=np.array([[1]*3,[2]*3,[255]*3])
        for first in ((6,0,0,0,0,0,0,0),(1,1,1,1,1,1,0,0),(1,4,0,1,0,0,0,0)):
            q,v=r.fourth(first)
            x=np.vstack((sample,q))
            types=r.offers([[6]+[0]*7,[0,6]+[0]*6,list(first)])[:4]
            allcounts=r.simulate(types,x)
            for i,spec in enumerate(types):
                np.testing.assert_array_equal(allcounts[i],r.svc.tally(spec,x))
                self.assertEqual(allcounts[i,3,v]==0,bool(spec[0]))

    def test_guard(self):
        x=[[1]*3,[2]*3,[255]*3,[254,254,255]]
        truth=r.svc.tally(g.BASIC,x)
        for c in range(8):
            self.assertEqual(g.matches(x,np.roll(truth,c,axis=1)),[int(c==0),int(c==1)])
        # A unanimous top can conceal a different lower ranking.
        alter=[0,[[0,2,1,3,4,5,6,7]]*6]
        self.assertEqual(g.matches(x,r.svc.tally(alter,x)),[1,0])
        self.assertFalse(np.array_equal(r.svc.tally(alter,[[6]]),r.svc.tally(g.BASIC,[[6]])))


if __name__=='__main__':
    unittest.main()
