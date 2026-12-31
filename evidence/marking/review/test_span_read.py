"""Disjoint fixtures and adversarial tests for the independent marking reader."""
from itertools import product
import os
import unittest
import numpy as np
if __package__:
    from . import span_read as s
else:
    import span_read as s


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = s.open_lib(os.environ.get('SPAN_LIB','work/.cache/marking/span_check.so'))

    def test_reach_all_byte_pairs(self):
        # Every coincidence of start/cancel, including final-line cancellation.
        for a,b in product(range(256),repeat=2):
            state=out=0
            for i in range(8):
                out |= state<<i
                state = ((a>>i)&1) | (state & ~((b>>i)&1))
            rep = 0x0101010101010101
            self.assertEqual(self.lib.marking_reach(rep*a,rep*b),out*rep)
        self.assertEqual(self.lib.marking_reach(0x8080808080808080,0),0)

    def test_batched_application(self):
        rng = np.random.default_rng(9824)
        ids = np.array([s.packed((k,rng.permutation(12)[:9].tolist()))
                        for k in s.LAWS[-2:] for _ in range(27)],np.uint64)
        for length in (8,24):
            x = rng.integers(4096,size=(17,length))
            expected = s.panel([s.decode(v) for v in ids],x)
            np.testing.assert_array_equal(s.expand(s.masks(self.lib,ids,x),length),expected)
        with self.assertRaises(ValueError):
            s.masks(self.lib,np.array([0]),x)

    def test_branch_totals(self):
        # Enumerate all outcomes and all post-hoc signs on a restricted support.
        rng = np.random.default_rng(9844)
        ids = np.sort(np.array([s.packed((k,rng.permutation(12)[:9].tolist()))
                        for k in s.LAWS[-2:] for _ in range(4)],np.uint64))
        g = rng.integers(4096,size=(128,24))
        late = np.zeros((8,16),dtype=np.uint32)
        late[:,0] = [1,9,5,5,9,1,1,1]
        rep,maj,_ = s.posterior(self.lib,ids,np.empty((0,8),np.uint8),g,late)
        outputs = s.panel(list(map(s.decode,ids)),g)
        def risk(p):
            sums = p.sum(axis=0)
            dist = np.count_nonzero(p[:,None]!=p[None],axis=(1,2,3))
            return [int(np.minimum(sums,len(p)-sums).sum()),int(dist[0]),int(dist.min())]
        np.testing.assert_array_equal(maj,outputs.sum(axis=0)>4)
        for keys,expected in [
            (['vote','first','medoid'],risk(outputs)),
            (['late_vote','late_first','late_medoid'],
             np.sum([risk(outputs[late[:,0]==val]) for val in (1,5,9)],axis=0))]:
            self.assertEqual([rep[z] for z in keys],list(expected))
        self.assertEqual(rep['branches'],3)
        self.assertEqual(min(risk(outputs ^ np.array(p)[:,None,None])[0]
                             for p in product((False,True),repeat=len(ids))),rep['signed_floor'])

    def test_sign_formula(self):
        for n in range(1,20):
            for k in range(1,1+n//2):
                for q in range(1+n//2):
                    for a in range(min(k,q)+1):
                        change = min(k-2*a,n-2*q-k+2*a)
                        self.assertGreaterEqual(n*change,k*(n-4*q)-2*a*(n-2*q))

    def test_collision_and_truncation(self):
        w = s.collision()
        x = s.orders(w['group'],'persistent')[:16]
        y = s.apply(x,('Sequence',w['assignment']))^w['flip']
        args = self.lib,x,y
        self.assertEqual(s.exhaustive(*args)[3],[14950,6658])
        with self.assertRaises(ValueError):
            s.exhaustive(*args,capacity=10)
        y[0,2] ^= 1
        with self.assertRaises(ValueError):
            s.exhaustive(*args)

    def test_control_alias_and_ties(self):
        x = s.goals(9100)
        report,out = s.controls([0,1,2],x)
        np.testing.assert_array_equal(out,x&1)
        self.assertEqual(report['weights'],[25,1,1])
        orders = np.zeros((16,8),int)
        orders[1] = 4095
        first,sign,flags,counts,_,_ = s.exhaustive(self.lib,orders,1-(orders&1))
        self.assertEqual((first,sign,flags,counts),(['flag',[0]],1,list(range(12)),[0,0]))
        f = s.score_set({'sample':(np.array([1,0]),np.zeros_like(x))},None,
                        np.array([0,0]),x,np.zeros_like(x))['sample']
        self.assertEqual(f['head'],0)


if __name__=='__main__':
    unittest.main()
