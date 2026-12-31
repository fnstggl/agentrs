import tempfile,unittest
from pathlib import Path
import numpy as np
from .train import advance,signature
from .practice import support,payoff,draw
from .effects import gradients,draw_pairs,offers,evidence,targets,init


class Learning(unittest.TestCase):
    def test_training_pair(self):
        for g in range(3):
            x,y,d=support(g,0,5)
            u,v=payoff(g,0,5)
            p,delay,h=draw(g,0,5)
            for z,response in [(x,y),(u,v)]:
                self.assertTrue(0<=z.min()<=z.max()<1<<d)
                for r in range(5):
                    for j in [0,len(z[r])-1]:
                        before=set()
                        for col,word in enumerate(z[r,j]):
                            on={0,1,2}
                            for layer in range(d//6):
                                if layer and delay[r]==layer:
                                    on,before=before,on
                                on={(k+step)%3 for k in on for step in (0,1)
                                    if (word>>p[r,layer*6+k*2+step])&1}
                            self.assertEqual(response[r,j,col],h[r,0,0]^int(bool(on)))
            for block in u[:,:32].reshape(-1,4,4,2):
                for row in block.transpose(1,0,2):
                    a=[int(v[0])+(int(v[1])<<d) for v in row]
                    self.assertEqual(len(set(a)),4)
                    self.assertEqual([int(a[0]^v).bit_count() for v in a],[0,1,1,2])

    def test_gradient_and_batch(self):
        x,y,d=support(50,0,5)
        ij=draw_pairs(50,0,5,d)
        f=offers(evidence(x,y,d),*ij)
        t=targets(*payoff(50,0,5),d,*ij,y[:,:1,:1])
        par=init(50)
        loss,grad=gradients(f,t,par)
        for w,dw in zip(par,grad):
            a=w.flat[0]
            w.flat[0]=a+1e-5
            up=sum(gradients(f,t,par)[0])
            w.flat[0]=a-1e-5
            dn=sum(gradients(f,t,par)[0])
            w.flat[0]=a
            self.assertAlmostEqual((up-dn)/2e-5,dw.flat[0],places=7)
        alt=offers(evidence(x[1:2],y[1:2]^1,d),*[v[1:2] for v in ij])
        for a,b in zip(f,alt):
            np.testing.assert_allclose(a[1],b[0],atol=1e-12)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as root:
            a,b=Path(root)/'first',Path(root)/'second'
            advance(50,100,a)
            x=advance(50,200,a)
            y=advance(50,200,b)
            for k in x:
                for u,v in zip(x[k],y[k]):
                    self.assertEqual(signature(*u),signature(*v))
