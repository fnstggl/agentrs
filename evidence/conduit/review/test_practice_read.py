"""Checks independent of the primary learning implementation."""
import unittest
from collections import Counter
if __package__:
    from . import practice_read as a
else:
    import practice_read as a

np=a.np


def fixture():
    g=6173
    install=a.source(g,0)
    d=install[0].shape[1]
    x,y=a.support(g,0,install,Counter())
    ij=a.pair_draw(a.rng(70098,g,0),d,(a.SIZE,64))
    u,v=a.payoff(g,0,install,ij,Counter())
    return install,d,x,y,ij,u,v


def scalar(p,delay,flip,row):
    stage=[]
    previous=set()
    for mask in row:
        available=set(range(3))
        for k in range(len(p)//6):
            if delay and delay==k:
                previous,available=available,previous
            available={(j+s)%3 for j in available for s in (0,1)
                       if mask>>p[6*k+2*j+s]&1}
        stage.append(int(bool(available))^int(flip))
    return stage


class Review(unittest.TestCase):
    def test_frontier(self):
        (p,delay,flip),d,x,y,ij,u,v=fixture()
        for seq,obs in ((x,y),(u,v)):
            for j in range(a.SIZE):
                ref=[scalar(p[j],delay[j],flip[j],word) for word in seq[j]]
                self.assertTrue(np.array_equal(ref,obs[j]))

    def test_sign_and_future(self):
        _,d,x,y,ij,u,v=fixture()
        f=a.features(x,y,d,*ij)
        t=a.credit(u,v,d,*ij,y[:,:1,:1])
        opposite=a.features(x,1-y,d,*ij)
        self.assertEqual(a.seal(*f),a.seal(*opposite))
        self.assertEqual(a.seal(*t),a.seal(*a.credit(u,1-v,d,*ij,1-y[:,:1,:1])))
        v[:,0,1]^=1
        self.assertNotEqual(a.seal(*t),a.seal(*a.credit(u,v,d,*ij,y[:,:1,:1])))
        self.assertEqual(a.seal(*f),a.seal(*a.features(x,y,d,*ij)))

    def test_credit_identity(self):
        _,d,x,y,(i,j),u,v=fixture()
        t=a.credit(u,v,d,i,j,y[:,:1,:1])
        g=2
        def signs(e):
            block=u[g,:,1:] if e<d else u[g,:,:-1]
            return 2*((block>>(e%d))&1)-1
        target=2*(v[g,:,1:]^y[g,0,0])-1
        for z in range(64):
            parity=signs(i[g,z])*signs(j[g,z])
            step=(z-25)*.01
            actual=((target**2)-(target-parity*step)**2).mean()
            self.assertAlmostEqual(actual,2*step*t[2][g,z]/d-step**2,places=13)

    def test_gradient(self):
        _,d,x,y,ij,u,v=fixture()
        f=a.features(x,y,d,*ij)
        t=a.credit(u,v,d,*ij,y[:,:1,:1])
        model=a.initial(230)[0]
        _,grad=a.reverse(f,t,model)
        for k,w in enumerate(model):
            idx=np.unravel_index(np.abs(grad[k]).argmax(),w.shape)
            old=w[idx]
            def loss(delta):
                w[idx]=old+delta
                y=a.forward(f,model)[0]
                return sum(np.mean((q-p)**2) for p,q in zip(y,t))
            perturb=1e-5
            numerical=(loss(perturb)-loss(-perturb))/(2*perturb)
            w[idx]=old
            self.assertAlmostEqual(grad[k][idx],numerical,places=8)


if __name__=='__main__':
    unittest.main()
