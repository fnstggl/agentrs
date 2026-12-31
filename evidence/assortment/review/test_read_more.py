"""Synthetic checks for support multiplicities, restoration, paid scores and tie handling."""
import unittest
import numpy as np
if __package__:
    from . import read_bank as rb, read_rival as rr, read_project as rp
    from .read_tapes import sha
else:
    import read_bank as rb, read_rival as rr, read_project as rp
    from read_tapes import sha


class More(unittest.TestCase):
    def test_volume(self):
        # One cover of multiplicity six drawn from two equal-signature rankings.
        bank={'members':[np.array([0,1])],'leaves':[np.zeros(6,int)]}
        proof=rp.catalogue(bank,2**6/720)
        self.assertEqual(proof,dict(ordered=64,unordered=7,static_functions=7))
        with self.assertRaises(ValueError):
            rp.catalogue(bank,1.)

    def test_pair_cost(self):
        c=np.array([[[6,0],[5,1],[2,4]],[[2,4],[3,3],[2,4]]],dtype='u1')
        self.assertEqual(rr.pair_cost(c,np.array([3,1]),[0,1,2]),52)
        self.assertEqual(rr.pair_cost(c,np.array([3,1]),[0,2]),24)

    def test_terminal_scores(self):
        tab=np.array([[0,0],[1,1]])
        y=np.zeros((2,8),int)
        y[0,0]=y[1,1]=6
        log=dict(offers=bytes(2*6*128).hex(),quantiles='example',tried=12288,eligible=2,
                 effective=2,unique=1,updates=[['','',sha(bytes(2*128))]]*12,hits=[12]*128)
        allow=np.array([True,True])
        _,hits,_=rb.variants(log,tab,y,allow,'example')
        self.assertEqual(hits.tolist(),log['hits'])
        with self.assertRaises(ValueError):
            rb.variants(dict(log,hits=[12]*127+[11]),tab,y,allow,'example')

    def test_cross_charge(self):
        bill=dict(cpu=1.,wall=1.,kib=10)
        base=dict(shared=bill,proposal=bill,selection=bill)
        v=dict(cost=dict(cpu=3.,wall=3.,kib=10),work=base)
        rb.costs(v,base,base)
        with self.assertRaises(ValueError):
            rb.costs(dict(v,work=dict(base,extra=bill)),base,base.copy())


if __name__=='__main__':
    unittest.main()
