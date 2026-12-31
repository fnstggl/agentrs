"""Checks of the conditional calculations on arbitrary synthetic groups."""
import unittest
import numpy as np
if __package__:
    from . import alias as a
else:
    import alias as a


class ConditionalTest(unittest.TestCase):
    def test_scan_boundary(self):
        shown=[[0],[1,2],[3,4],[5,6]]
        masks,keys,free=a.universe(shown)
        self.assertEqual(free,list(range(7,24)))
        # Exactly five of seventeen free slots can join the first route.
        x=[[3,4*7]+[3]*6]*16
        u=a.charges(masks,x,False)
        obs=np.full(16,7,dtype=np.uint8)
        hist,cells,same=a.count(u,keys,obs,obs,3)
        self.assertEqual(hist[16],a.M*5//17)
        self.assertEqual(hist[0],a.M*12//17)
        self.assertEqual(same[0],hist[16])
        self.assertTrue(np.all(cells[16,:,0]&1))
        self.assertTrue(np.all((cells[0,:,0]&1)==0))

    def test_clock(self):
        groups=[list(range(j,24,4)) for j in range(4)]
        masks=np.array(list(map(a.bits,groups)),dtype=np.int32)
        x=np.random.default_rng(177).integers(96,size=(64,8))
        for extend in [True,False]:
            z=a.charges(masks,x,extend)
            np.testing.assert_array_equal(z.sum(0),a.paid(groups,x,extend))
            self.assertEqual(a.paid(groups,[[1]*8],extend)[0],1 if extend else 4)

    def test_caps(self):
        f=np.zeros((8,16),dtype=np.uint8)
        g=np.zeros((8,512),dtype=np.uint8)
        # Two mechanisms disagree by six, so any shared action loses at
        # least four capped fare units across both labels.
        g[4]=6
        cells=np.zeros((17,2,3),dtype=np.uint32)
        cells[16]=[[1,2,4],[2,4,8]]
        lookup=np.zeros(4*a.N,dtype=np.int32)
        lookup[2]=4
        d=a.bound([0]*16+[2],cells,lookup,f,f[0],g)
        self.assertEqual(d['upper'],.5)
        with self.assertRaises(AssertionError):
            a.bound([0]*16+[2],cells,lookup,f,1+f[0],g)
        cells[16,0]=[1,2,3]
        with self.assertRaises(AssertionError):
            a.bound([0]*16+[2],cells,lookup,f,f[0],g)

    def test_one_extra(self):
        if __package__:
            from .alias_value import next_bound
        else:
            from alias_value import next_bound
        f=np.zeros((8,17),dtype=np.uint8)
        g=np.zeros((8,512),dtype=np.uint8)
        g[4]=6
        cells=np.zeros((17,2,3),dtype=np.uint32)
        cells[16]=[[1,2,4],[2,4,8]]
        lookup=np.zeros(4*a.N,dtype=np.int32)
        lookup[2]=4
        d=a.bound([0]*16+[2],cells,lookup,f[:,:16],f[0,:16],g)
        eq=next_bound(d,cells,lookup,f,f[0,:16],g)
        self.assertEqual(eq['lower17'],.5)
        f[4,-1]=1
        extra=next_bound(d,cells,lookup,f,f[0,:16],g)
        # Identifying one of two far-apart labels by one distinct bill.
        self.assertAlmostEqual(extra['lower17'],.9+.5*7/80)
