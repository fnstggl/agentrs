"""Adverse fixtures and a directional check on the straight-through derivative."""
import unittest
import numpy as np
import torch

if __package__:
    from . import train_replay as a
else:
    import train_replay as a


def local_surrogate(c,d,x,y,n,shift,eps):
    # Anchor every rounding residual at its unperturbed value. Local
    # derivatives then pass through each integer projection with slope one.
    m = len(x)
    words = np.concatenate((x[:,:n],x[:,24:]),1)
    mul = 2*(words%2)-1
    def pick(v):
        return v.reshape(m,18,3)[np.arange(m)[:,None,None],words//2]
    def nearest(v):
        return np.sign(v)*np.floor(np.abs(v)+.5)
    base = pick(nearest(c))
    tangent = pick(eps*d)
    z,h = 0.,0.
    trace = []
    for t in range(8):
        def step(w,q):
            s = mul[:,:,t]
            return np.tanh((w[:,:,t,0]*s+q*(w[:,:,t,1]+s*w[:,:,t,2]))/16)
        origin = step(base,z)
        raw = step(base+tangent,h)
        z = nearest(32*origin)/32
        h = z+(raw-origin)
        trace.append(h)
    z = np.stack(trace,axis=2)
    probs = np.stack([i+j*z for i in (.4,.5,.6) for j in (.34,-.34)],axis=1)
    paid = probs[:,:,:n]
    unnorm = np.prod(np.where(y[:,None,:n],paid,1-paid),axis=(2,3))
    p = np.einsum('bk,bkij->bij',unnorm/unnorm.sum(1,keepdims=True),probs[:,:,n:])
    goal = np.roll(y[:,24:],int(shift),axis=0)
    return -np.log(np.where(goal,p,1-p)).mean(), ((p-goal)**2).mean()


class TrainingReplayTests(unittest.TestCase):
    def test_price_and_tapes(self):
        x,y = a.generate(0,0)
        self.assertEqual(a.price(len(x))['actions'],32000)
        self.assertTrue(np.all(x[:,0]==32) and np.all(x[:,1]==33))
        self.assertEqual(a.digest(y.tobytes()),'3545ba89a0ca55e8775e0cd38297f21cdec67f915deb2c42047c2aa7054f33f7')
        self.assertTrue(np.all((y==0)|(y==1)))
        for w in x[::2,2:].reshape(-1,8):
            self.assertLessEqual(len(set(w//4)-{8}),1)

    def test_features(self):
        x = np.full((1,4,8),33,np.int16)
        y = np.ones((1,4,8),np.int8)
        f = a.features(x,y)[0,8,0].numpy()
        # Tied anchors give negative orientation. The same slot accounts
        # for all 32 reports but only 28 within-word prior transitions.
        self.assertAlmostEqual(float(f[0]),-32/np.sqrt(33),places=5)
        self.assertAlmostEqual(float(f[15]),28/np.sqrt(33),places=5)
        self.assertAlmostEqual(float(f[17]),-28/np.sqrt(33),places=5)
        self.assertAlmostEqual(float(f[19]),0.)
        self.assertEqual(f[-2:].tolist(),[0.,1.])

    def test_untouched_gap(self):
        x,y = [v[:4].copy() for v in a.generate(0,1)]
        model = a.initialize(0)
        with torch.no_grad():
            first = a.prediction(model,x,y,8)
            x[:,8:24] = (x[:,8:24]+3)%36
            y[:,8:24] ^= 1
            second = a.prediction(model,x,y,8)
            self.assertEqual([v.item() for v in first],[v.item() for v in second])
            self.assertNotEqual(first[0].item(),a.prediction(model,x,y,8,True)[0].item())

    def test_credit(self):
        x,y = [v[:4] for v in a.generate(91,8)]
        rng = np.random.default_rng(85180)
        c = rng.integers(-16,17,(4,9,2,3)).astype('f')+.125
        d = rng.normal(size=c.shape)
        for shift in (False,True):
            theta = torch.tensor(c,requires_grad=True)
            l,m = a.objective(theta,x,y,8,shift)
            l.backward()
            def score(t):
                return local_surrogate(c.astype(float),d,x,y,8,shift,t)
            ce, mse = score(0.)
            self.assertAlmostEqual(l.item(),ce,places=5)
            self.assertAlmostEqual(m.item(),mse,places=5)
            approx = (score(.0001)[0]-score(-.0001)[0])/.0002
            derivative = (theta.grad.numpy()*d).sum()
            self.assertAlmostEqual(derivative,approx,delta=3.e-7)
            self.assertGreater(abs(derivative),1.e-6)


if __name__=='__main__':
    unittest.main()
