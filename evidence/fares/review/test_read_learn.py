"""Independent toy cases and tampering checks for the instructional signals."""
import copy
import gzip
import json
import unittest
import numpy as np
import torch

if __package__:
    from . import read_learn as r
else:
    import read_learn as r


class LearnSignals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_noisy_trade(self):
        x=np.zeros((81,16),int)
        for a in range(9):
            for b in range(9):
                x[a*9+b]=[a,b]*8
        q=r.returns(x)
        np.testing.assert_array_equal(q,r.returns(-x))
        for (a,b),row in zip(x[:,:2],q):
            f=lambda u:min(4,abs(b-u))
            self.assertEqual(row.tolist(),[(f(8)-f(a))/4]*7+[(f(a)-f(1))/4])
        self.assertEqual(r.expected(),dict(same=.85,separate=-.841796875,
                                           issue=-.61875,extend=.6459375))

    def test_meter_timing(self):
        batch,measure=r.episode(3,0)
        y,ideal=measure()
        self.assertEqual(y.shape,(25,16))
        self.assertTrue(np.isin(ideal[:,:7],(-1,1)).all())
        self.assertTrue(np.isin(ideal[:,-1],(-.75,.75)).all())
        with self.assertRaises(ValueError):
            measure()
        words=np.asarray([[1]*8,[0,5,0,5,0,5,0,5],[3]*8])
        sim=r.clean(np.stack([words]*4),np.array([[0,1,2,3]]*4),
                    [2,2,3,3],[0,1,0,1])
        self.assertEqual(sim.tolist(),[[4,8,8],[1,8,8],[4,4,8],[1,2,8]])

    def test_incidence(self):
        x=np.array([[[1]*8,[0,4,0,4,0,4,0,4],[3]*8]])
        f,t,h=r.incidence(4,x,np.array([[-4,5,8]]))
        self.assertEqual(t.tolist(),[1])
        # Seven adjacent cross-route hits and five at distance three.
        # Multiplicity >4 is clipped in the pair and omitted from coverage.
        np.testing.assert_array_equal(f[0,18:],np.array([1,0,1,0,0,0,0,1]))
        np.testing.assert_array_equal(f[0,9:16],np.array([0,1.5,0,0,0,0,0]))
        self.assertEqual(h[0,18+10],1.75)
        self.assertEqual(h[0,18+4],1.)

    def test_before_and_permutation(self):
        data=[r.read_scaled(r.ROOT,r.PRIOR,0,j)for j in range(2)]
        models,rows,_=zip(*data)
        def verify(current):
            return r.signal_checks(0,0,*r.episode(0,0),current,models)
        self.assertEqual(verify(rows)['committed_gradients'],2)
        for field in ('before','grad','returns','prefix','targets','after'):
            damaged=copy.deepcopy(rows)
            damaged[1][0][field]='a'*64
            with self.assertRaises(ValueError):
                verify(damaged)
        damaged=copy.deepcopy(rows)
        damaged[1][0]['targets']=rows[0][0]['targets']
        with self.assertRaises(ValueError):
            verify(damaged)

    def test_real_prefix(self):
        # First group's paid Issue tape. No fresh targets or grades.
        read=lambda name:json.loads(gzip.decompress((r.ROOT/(name+'.json.gz')).read_bytes()))[3]
        t,a=read('buy-active'),read('guided-active')
        self.assertEqual(t['k'],'Issue')
        weight=torch.load(r.PRIOR/'0-0-10000.pt',map_location='cpu',weights_only=True)
        for n,suffix in [(16,''),(32,'-cold')]:
            pub=r.incidence(24,np.asarray([t['x'][:n]]),np.asarray([t['y'][:n]]))
            for action,steps in [('guide',2),('local',0)]:
                w=a['arms'][action+suffix]['work']
                self.assertEqual(w['prior'],weight['sha'])
                self.assertEqual(w['tensors'],[r.digest([q])for q in pub])
                d,c=r.inference(weight['net'],24,pub,steps=steps)
                dm,cm=r.matrix(weight['net'],24,pub,steps)
                np.testing.assert_allclose(d.numpy(),dm,atol=1.e-5,rtol=0)
                np.testing.assert_allclose(c.numpy(),cm,atol=1.e-5,rtol=0)
                s=d[0].numpy()
                self.assertEqual(np.rint((s+s.T)*2048).astype('<i2').tobytes().hex(),
                                 w['value'])
                self.assertEqual(int(np.rint(c.item()*4096)),w['timing'])


if __name__=='__main__':
    unittest.main()
