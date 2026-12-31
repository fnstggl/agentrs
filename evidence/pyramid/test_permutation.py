import unittest
from random import Random
from .host import world,device
from .buy import sequence
from .solve import pooled,forecast,selection
import numpy as np


class Search(unittest.TestCase):
    def test_scores(self):
        for k in ('Flat','Flip','Tap','Drop','Carry'):
            setup,sign=world(963,k)
            data = sequence('uniform',device((setup,sign)))
            x,y=data['x'],data['y']
            expected = forecast(setup,x)
            np.testing.assert_array_equal(y,7-expected if sign else expected)
            for n in (16,32):
                a,v = pooled(x[:n],y[:n],2)
                self.assertEqual(v['errors'],np.count_nonzero(forecast(a,x[:n])!=expected[:n]))
                self.assertEqual((a,v),pooled(x[:n],y[:n],2))
                self.assertLessEqual(v['errors'],selection(x[:n],y[:n],'library')[1]['errors'])
