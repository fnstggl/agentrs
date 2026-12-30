from io import BytesIO
import unittest
import numpy as np
import torch
from . import host,features
from .experience import batch,create,BATCH
from .fit import initial,example,update,new,configure
from .adapt import from_rows


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure()

    def test_responses(self):
        h=110342
        tape,y,z,w=batch(h,3)
        rng=np.random.default_rng([417932,h,3])
        cases=[create(rng) for _ in range(BATCH)]
        for i,(g,f) in enumerate(cases):
            self.assertLessEqual(len(g),4)
            self.assertLessEqual(sum(d for a,b,d,s in g),2)
            for x,bits in [(tape,y),(z,w)]:
                self.assertEqual([host.answer(g,f,a,b) for a,b in x[i].tolist()],bits[i].tolist())
            rows=[[a,b,int(v)] for (a,b),v in zip(tape[i].tolist(),y[i])]
            m,x,_=from_rows(rows)
            a,b=features.matrix(tape[i])
            np.testing.assert_equal(m[0],(a+.5)*(2*(y[i]^f)-1))
            np.testing.assert_equal(x[0],b*(2*(y[i]^f)-1)[:,None])

    def test_permute(self):
        data,_=example(110343,1)
        m,x,d=data[0][0]
        model=new(110343).eval()
        with torch.no_grad():
            result=model(m,x,d)[-1][0]
            # Any permutation of columns encompasses the team relabeling group.
            perm=torch.randperm(x.size(-1))
            sign=2*torch.randint(2,(x.size(-1),))-1
            candidate=model(m.flip(1),x.flip(1)[:,:,perm]*sign,d[:,perm])[-1][0]
            torch.testing.assert_close(result[:,perm]*sign,candidate,rtol=2e-4,atol=3.e-6)
            small=model(m[:1],x[:1],d[:1])[-1][0]
            torch.testing.assert_close(small,result[:1],rtol=2e-4,atol=3.e-6)
            self.assertGreater(float((result-model(m,x,d,1)[-1][0]).abs().max()),1e-4)

    def test_gradient(self):
        args=example(110344,2)[0][0]
        model=new(110344).double()
        args=[tuple(x.double() for x in c) for c in args]
        model.loss(*args).backward()
        p=model.rank.weight
        v=p.grad.abs().argmax()
        self.assertGreater(abs(float(p.grad[0,v])),1e-4)
        with torch.no_grad():
            p[0,v]+=1e-5
            plus=model.loss(*args)
            p[0,v]-=2e-5
            minus=model.loss(*args)
            self.assertAlmostEqual(float(p.grad[0,v]),float((plus-minus)/2e-5),places=7)

    def test_resume(self):
        h=110345
        make=lambda:[initial(h) for _ in range(3)]
        full=update(h,0,100,make())[1]
        raw,r=update(h,0,40,make())
        models=make()
        for (agent,opt),(w,s) in zip(models,torch.load(BytesIO(raw),weights_only=True)):
            agent.load_state_dict(w)
            opt.load_state_dict(s)
        end=update(h,40,100,models)[1]
        self.assertEqual(full['digests'],end['digests'])
        self.assertEqual(full['steps'],r['steps']+end['steps'])
        self.assertEqual(len(set(full['digests'])),3)


if __name__=='__main__':
    unittest.main()
