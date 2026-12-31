import unittest
import numpy as np
from .learn import prepare,initial,tape,objective,update,grammar,simulate
from .train import initialize,step,encode,decode
from .records import canonical


class Update(unittest.TestCase):
    def test_gradient(self):
        d=prepare(0,tape(0)[500])
        w=initial(9)
        for swap in (False,True):
            v,g,_=objective(w,d,swap)
            for h in range(3):
                r=np.random.default_rng(817+h).normal(size=w.shape)
                q=(objective(w+1e-6*r,d,swap)[0]-objective(w-1e-6*r,d,swap)[0])/2e-6
                self.assertAlmostEqual(g@r,q,places=7)

    def test_independence(self):
        i,y,q,f=prepare(0,tape(0)[500])
        w=initial(1)
        _,_,a=objective(w,(i,y,q,f))
        _,_,b=objective(w,(i,y,q,f[::-1]))
        np.testing.assert_array_equal(a,b)
        p=update(w,i,y)[0]
        y[1:]=y[1:,::-1]
        np.testing.assert_array_equal(p[0],update(w,i,y)[0][0])
        perm=np.random.default_rng(1).permutation(8)
        words=8*(i//8)+perm[i%8]
        p2=update(w,words,y[:,:,np.argsort(perm)])[0]
        np.testing.assert_allclose(p[0],p2[0],atol=1e-12)

    def test_resume(self):
        a=initialize(2)
        b=initialize(2)
        rows=tape(0)
        for j in range(1,6):
            d=prepare(2,rows[499+j])
            if j==3:
                b=decode(encode(b))
            self.assertEqual(step(a,j,d),step(b,j,d))
        self.assertEqual(canonical(encode(a)),canonical(encode(b)))

    def test_choice(self):
        w,t=grammar()
        ids=np.array([[1011,3907,40319]]*2)
        seq=np.array([[[12,12,7],[4,17,255]]]*2,dtype='u1')
        z=simulate(seq,np.array([0,1]),ids)
        for b in range(2):
            for j,p in enumerate(ids[b]):
                for m,x in enumerate(seq[b]):
                    old=8
                    for mask in x:
                        if b and int(mask)>>old&1:
                            continue
                        old=next(int(k) for k in w[p] if int(mask)>>int(k)&1)
                    self.assertEqual(int(z[b,m,j]),old)
