"""Adverse training probes without saved weights or acquisition records."""
import unittest
import numpy as np
if __package__:
    from . import train_check as audit
else:
    import train_check as audit

m = audit.m


class Challenge(unittest.TestCase):
    def test_feature_symmetries(self):
        x = np.array(m.draw(310601,16))
        y = x[...,2]-x[...,3]
        z,f,roles = audit.analytic(x,y)
        self.assertEqual(f.shape,(135,58))
        self.assertEqual(roles.shape,(135,6))
        np.testing.assert_array_equal(f,audit.analytic(x,-y)[1])
        self.assertTrue(np.any(f!=audit.analytic(x,np.roll(y,1,axis=0))[1]))
        # First addition in the slate repeats a channel. Only one incidence.
        np.testing.assert_array_equal(z[36],x[...,0]*2)
        self.assertEqual(roles[36].sum(),1)
        self.assertEqual(roles[37].sum(),2)
        np.testing.assert_array_equal(f[37,16:32],.5*(f[0,:16]+f[1,:16]))
        np.testing.assert_array_equal(f[37,32:48],abs(f[0,:16]-f[1,:16]))

    def test_eligibility_and_rewards(self):
        i = 310621
        common = m.draw(9419102,2)
        x = np.array(m.OPEN+common+m.draw(9519102+i,28))
        data = dict(i=i,x=audit.sha(x.astype('i1').tobytes()),y=x[:16,:,0].tolist(),
                    hits=[128]+[1]*134,shifted=[1]*135,verified=True,site=[])
        self.assertIsNone(audit.prepare([dict(data,site=None),dict(data,verified=False)],common))
        with self.assertRaises(ValueError):
            audit.prepare([dict(data,x='0'*64)],common)
        with self.assertRaises(ValueError):
            audit.prepare([dict(data,hits=[128]*134)],common)
        with self.assertRaises(ValueError):
            audit.prepare([dict(data,shifted=[129]*135)],common)
        batch = audit.prepare([data],common)
        self.assertEqual(batch[0].shape,(1,16,8,6))
        self.assertEqual(batch[-1][:,0,0].tolist(),[128.,1.])


if __name__=='__main__':
    unittest.main()
