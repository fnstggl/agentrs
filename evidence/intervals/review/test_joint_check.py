"""Synthetic leakage, credit and perturbation checks without any new measurements."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
if __package__:
    from . import joint_check as check
    from . import slates
else:
    import joint_check as check
    import slates

f = check.f
v = f.v


class Pair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.x = f.inputs(370045)
        cls.z = f.signals(cls.x)
        cls.y = cls.x[:16,:,4]
        cls.parent = np.array([0,1,2,3,1,0])
        cls.ids = np.arange(6,38).reshape(2,16)
        cls.sites = (0,2)

    def observed(self,z):
        return f.features(z,self.y,self.parent,self.sites,self.ids)

    def test_no_joint_or_future(self):
        calls = []
        base = f.execute
        def only_single(x,rows,wires):
            self.assertEqual(x.shape,(105,16,8))
            self.assertTrue(np.all((rows!=self.parent[:4]).sum(1)<=1))
            calls.append(len(rows))
            return base(x,rows,wires)
        with patch.object(f,'execute',only_single):
            features = self.observed(self.z[:,:16])
        self.assertEqual(calls,[33])
        altered = self.x.copy()
        altered[16:] *= -1
        np.testing.assert_array_equal(features,self.observed(f.signals(altered)[:,:16]))
        with self.assertRaises(ValueError):
            self.observed(self.z)

    def test_teacher(self):
        future = -self.x[16:,:,2]
        score,log = f.credits(self.z,self.y,self.parent,self.sites,self.ids,future)
        for j in (0,17,119,255):
            pair = self.parent.tolist()
            a,b = divmod(j,16)
            pair[0],pair[2] = int(self.ids[0,a]),int(self.ids[1,b])
            pred = v.totals(slates.decode(pair),self.x)
            sign,_ = v.orientation(pred[:16],self.y)
            right = sign*pred[16:]==future
            self.assertEqual(log['signs'][j],'+' if sign>0 else '-')
            self.assertEqual(float(score[j]),8*right.mean()+4*right[:,-1].mean())
        other,edited = f.credits(self.z,self.y,self.parent,self.sites,self.ids,-future)
        self.assertEqual(log['signs'],edited['signs'])
        self.assertEqual(log['forecast'],edited['forecast'])
        self.assertTrue((score!=other).any())

    def test_pathways(self):
        features = torch.tensor(self.observed(self.z[:,:16])[None],dtype=torch.float64)
        blind,sep,live = [check.fresh(mode)[0].double() for mode in ('blind','separate','live')]
        def change(x):
            y = x.clone()
            y[...,14:32] += 1.3
            y[...,46:] -= .7
            return y
        self.assertTrue(torch.equal(blind(features),blind(change(features))))
        self.assertFalse(torch.equal(live(features),live(change(features))))
        z = sep(features).reshape(16,16)
        self.assertLess((z-z[:,:1]-z[:1]+z[0,0]).abs().max().item(),1e-12)
        edited = features.clone()
        edited[...,64:] = 0.
        self.assertTrue(torch.equal(sep(edited),sep(features)))
        # One finite-difference derivative in an interaction feature.
        target = torch.arange(256,dtype=features.dtype)[None]/32
        def objective():
            return -(target.softmax(-1)*live(features).log_softmax(-1)).sum()
        objective().backward()
        p = live.layers[0].weight
        i,j = np.unravel_index(int(p.grad[:,64:].abs().argmax()),(64,19))
        j += 64
        grad = p.grad[i,j].item()
        self.assertGreater(abs(grad),1e-6)
        with torch.no_grad():
            x = p[i,j].item()
            p[i,j] = x+1e-5
            hi = objective().item()
            p[i,j] = x-1e-5
            lo = objective().item()
            p[i,j] = x
        self.assertAlmostEqual((hi-lo)/2e-5,grad,places=8)


if __name__=='__main__':
    unittest.main()
