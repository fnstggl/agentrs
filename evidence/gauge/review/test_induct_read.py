"""Adversarial tests for prefix features, orientation and serialized releases."""
import unittest
import numpy as np
import torch
from gauge.review import gauge_source as a
if __package__:
    from . import induct_state as s, induct_read as r
else:
    import induct_state as s, induct_read as r


class RecurrentRead(unittest.TestCase):
    def test_signed_features(self):
        x = a.OPEN+[[0]*8,[3]*8]
        y = [[0]*8,[1]*8,[0]*8,[1]*8]
        z,up,count = s.features(x,y)
        self.assertEqual(up,8)
        self.assertEqual(count.tolist()[:2],[8,8])
        swapped,down,_ = s.features(x,[[1-j for j in row] for row in y])
        self.assertEqual(down,-8)
        self.assertTrue(torch.equal(z,swapped))
        # There are seven adjacent positions per order. Receptions on the
        # last and first positions of successive orders must never be joined.
        self.assertAlmostEqual(z[0,0,0,15].item(),7/3,places=6)
        self.assertAlmostEqual(z[0,0,1,15].item(),7/3,places=6)
        y[1] = [0]*8
        self.assertEqual(s.features(x,y)[1],0)

    def test_coordinate_conjugacy(self):
        weights = np.arange(-27,27).reshape(18,3)
        x = [list(range(8)),list(range(28,36))]
        output = s.scalar_simulator(weights,x)
        q,mult = s.controls(weights,'sham')
        np.testing.assert_array_equal(mult*s.scalar_simulator(q,x),output)
        self.assertTrue((s.controls(weights,'history')[0][:,1:]==0).all())
        self.assertTrue((s.controls(weights,'interaction')[0][:,2]==0).all())
        np.testing.assert_array_equal(s.controls(weights,'format')[0][1::2],weights[::2])
        self.assertEqual(s.nearest(np.array([-1.5,-.5,.5,1.5])).tolist(),[-2,-1,1,2])

    def test_emission_and_tampering(self):
        sample = a.read('learn-info')[3]['arms']
        for arm in ('live','history','sham'):
            record = sample[arm]
            z = r.transition(np.array(record['weights']),record['output'],record)
            self.assertEqual(z.shape,(65,36))
            with self.assertRaisesRegex(ValueError,'graph price'):
                r.transition(np.array(record['weights']),record['output'],dict(record,units=0))
            with self.assertRaisesRegex(ValueError,'byte identity'):
                r.transition(np.array(record['weights']),record['output'],dict(record,sha='0'*64))
        self.assertEqual(sample['sham']['units']-sample['history']['units'],37)

    def test_zero_gate(self):
        flat = np.zeros((18,3),int)
        z = s.scalar_simulator(flat,[list(range(8))])
        self.assertEqual(np.count_nonzero(z),0)
        self.assertEqual(r.functions()[0].size,129*65)
        self.assertEqual(r.functions()[1].size,6145)


if __name__=='__main__':
    unittest.main()
