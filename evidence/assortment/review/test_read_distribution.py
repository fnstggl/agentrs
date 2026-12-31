"""Small independent fixtures for chronology, recurrence and optimizer checks."""
import unittest
import numpy as np
if __package__:
    from . import read_distribution as r
else:
    import read_distribution as r


def fixture():
    gen=np.random.default_rng(7249013)
    def part(n):
        shape=(3,n,7)
        actions=gen.integers(8,size=shape)+8*np.arange(3*n).reshape(3,n,1)
        observed=gen.multinomial(4,[.125]*8,size=(3,n))/4
        return actions,observed
    return (*part(4),*part(2))


def direct(theta,data):
    # Explicit loops on the synthetic fixture for an independent forward check.
    i,y,q,_=data
    b,n,w=i.shape
    m=q.shape[1]
    a=theta.reshape(9,24)
    outputs=np.zeros((b,m,8))
    for case in range(b):
        score=np.zeros(w)
        last=np.zeros((n,8))
        mass=np.ones(w)/w
        for step in range(4):
            now=np.zeros_like(last)
            for t in range(n):
                for voter in range(w):
                    now[t,i[case,t,voter]%8]+=mass[voter]
            if step==0:
                init=now.copy()
            update=np.zeros_like(last)
            for t in range(n):
                for k in range(8):
                    u,v=y[case,t,k],now[t,k]
                    d=np.log((u+.02)/(v+.02))
                    f=[u,v,init[t,k],u-v,d,(step+1)/4,last[t,k],1.]
                    hidden=np.tanh(sum(scale*vec for scale,vec in zip(f,a[:8])))
                    update[t,k]=d/4+np.dot(hidden,a[8])
            for voter in range(w):
                score[voter]+=sum(update[t,i[case,t,voter]%8] for t in range(n))/np.sqrt(n)
            mass=np.exp(score)/np.exp(score).sum()
            last=update
        for t in range(m):
            for voter in range(w):
                outputs[case,t,q[case,t,voter]%8]+=mass[voter]
    return outputs


class Read(unittest.TestCase):
    def test_response(self):
        r0=r.generate(0,0)
        x,y=r0
        row=dict(batch=0,before=r.digest(x),x=x.tobytes().hex(),y=y.tobytes().hex())
        broken=dict(row,y='ff'+row['y'][2:])
        with self.assertRaisesRegex(ValueError,'response'):
            r.prepare(0,broken)
        y0=np.nonzero(y[:,0]==4)[1]
        np.testing.assert_array_equal((y0+1)%8,np.nonzero(y[:,1]==4)[1])

    def test_chronology(self):
        data=fixture()
        theta=r.start(0)[0]
        loss,g,pred=r.evaluate(theta,data,False)
        np.testing.assert_allclose(pred,direct(theta,data),rtol=1.e-14,atol=1.e-14)
        altered=(*data[:3],data[3][:,:,::-1])
        _,g2,q=r.evaluate(theta,altered,False)
        self.assertFalse(np.array_equal(g,g2))
        np.testing.assert_array_equal(pred,q)
        loss2,_,swapped=r.evaluate(theta,data,True)
        np.testing.assert_array_equal(pred,swapped)
        self.assertAlmostEqual(loss2,((pred-np.roll(data[3],1,axis=0))**2).sum()/6)
        self.assertNotEqual(loss,loss2)

    def test_grad(self):
        data=fixture()
        theta=r.start(0)[0]
        for swap in (False,True):
            _,g,_=r.evaluate(theta,data,swap)
            truth=np.roll(data[3],int(swap),axis=0)
            def objective(z):
                return np.sum((direct(z,data)-truth)**2)/6
            for i in (1,78,122,156,181,203,215):
                d=np.zeros_like(g)
                d[i]=1.e-5
                self.assertAlmostEqual((objective(theta+d)-objective(theta-d))/2.e-5,
                                       g[i],places=8)

    def test_resume(self):
        a=r.start(2)
        b=a.copy()
        data=fixture()
        for k in range(1,8):
            for current in (a,b):
                _,g,_=r.evaluate(current[0],data,False)
                r.step(current,k,g)
            if k==3:
                snap=r.serialize({'x':b})['x']
                b=np.frombuffer(bytes.fromhex(snap),'<f8').copy().reshape(3,-1)
        self.assertEqual(r.digest(a),r.digest(b))


if __name__=='__main__':
    unittest.main()
