"""Synthetic witnesses, timing probes and controls for co-survival."""
import unittest
import numpy as np
if __package__:
    from . import strip_read as q
else:
    import strip_read as q


class Check(unittest.TestCase):
    def test_orientation(self):
        # Two old edges and one current edge, current coordinates first.
        a=np.array([[1<<12 | 65<<18]*4])
        i=np.array([[12,12,18]])
        j=np.array([[18,6,24]])
        empty,single,cross=q.rewards(a,18,i,j)
        self.assertFalse(empty.any())
        self.assertEqual(np.flatnonzero(single).tolist(),[12,18,24])
        self.assertEqual(cross.tolist(),[[36.,0.,36.]])

    def test_minimal(self):
        p=np.arange(18).reshape(1,18)
        terms=q.paths((p,np.array([1]),np.array([0])))
        witness=np.array([[(1<<18)|64|4096]])
        q.certify(witness,terms,18)
        for bad in (witness|2,witness^1<<6^1<<8):
            with self.assertRaises(ValueError):
                q.certify(bad,terms,18)

    def test_packing(self):
        # Changing the first pair alters the first response of the
        # next pair, but cannot alter its second response.
        terms=q.paths((np.arange(18).reshape(1,18),np.array([1]),np.array([1])))
        full=(1<<18)-1
        z=np.array([[full,full,full,full]*2])
        first=q.response(terms,18,np.array([1]),z)
        z[0,1]=0
        second=q.response(terms,18,np.array([1]),z)
        self.assertNotEqual(first[0,2],second[0,2])
        self.assertEqual(first[0,3],second[0,3])

    def test_dependent_offers(self):
        score=np.array([[2.,4.,6.,2.]])
        valid=np.array([[True,True,True,False]])
        np.testing.assert_array_equal(q.centered(score,valid),[[-2,0,2,0]])
