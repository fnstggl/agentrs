"""Boundary examples for a fresh first crossing and a locked refit."""
import unittest
if __package__:
    from . import curve_read as r
else:
    import curve_read as r


class FirstReadback(unittest.TestCase):
    def test_last_price(self):
        never=r.first_success([0.]*7,1.)
        final=r.first_success([0.]*6+[.95],0.)
        self.assertEqual((never['price'],final['price']),(832,832))
        self.assertTrue(never['censored'])
        self.assertFalse(final['censored'])

    def test_return(self):
        p=r.first_success([0.,0.,0.,0.,.95,.94,1.],1.)
        self.assertTrue(p['reversed'])
        self.assertEqual(p['price'],208)
        self.assertEqual(p['primitive'],[0.]*6)

    def test_start(self):
        p=r.first_success([1.]+[.96]*6,.1)
        self.assertEqual(p['price'],0)
        self.assertFalse(p['reversed'])
        self.assertEqual(p['primitive'],[1.]*6)

    def test_difference(self):
        z=r.delta([1.]*8,[0.]*8)
        self.assertEqual(z[0],[1.]*8)
        self.assertEqual(z[1],100)
        self.assertLess(z[2],0)
        self.assertEqual(z[3],100)
