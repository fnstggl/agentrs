"""Simulated fixtures. No participant data and no human performance claims."""
import unittest
from paired_session import torch,world,session,collect


def dummy(x,y,o):
    assert x.shape==(8,5) and y.shape==(8,) and o.shape==(48,5)
    assert y.untyped_storage().nbytes()==8*y.element_size()
    return lambda used:len(used),lambda k,z:None,lambda q:[float(y.mean())]*len(q)


class TestSession(unittest.TestCase):
    def test_hidden(self):
        x,y,*_=world(9238416)
        for budget in (0,4):
            before,z=collect(x,y,budget,dummy)
            self.assertEqual(before,list(range(budget)))
            t=y.clone()
            t[12:]=82.
            after,v=collect(x,t,budget,dummy)
            self.assertEqual(before,after)
            self.assertTrue(torch.equal(z,v))

    def test_buy(self):
        x,y,*_=world(9238417)
        for k in [-1,0,48]:
            with self.assertRaises(ValueError):
                collect(x,y,4,lambda *_:(lambda used:k,lambda *args:None,None))

    def test_nan(self):
        x,y,*_=world(9238418)
        with self.assertRaises(ValueError):
            collect(x,y,0,lambda *_:(None,None,lambda q:[float("nan")]*16))

if __name__=='__main__':
    unittest.main()
