from io import BytesIO
import unittest
import torch
from .fit import configure,new as estimator
from .teach import examples,new,save


class Credit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure()

    def test_experience(self):
        h=689121
        (normal,rotated),sig=examples(h,1,estimator(h))
        self.assertTrue(torch.equal(normal[0],rotated[0]))
        self.assertEqual(len(sig),64)
        self.assertTrue(all(torch.equal(x.roll(1,0),y) for x,y in zip(normal[1],rotated[1])))
        x=normal[0].double()
        y=tuple(t.double() for t in normal[1])
        agent=new(h)[0].double()
        agent.loss(x,y).backward()
        p=agent.evaluate[-1].weight
        k=p.grad.abs().argmax()
        self.assertGreater(abs(float(p.grad[0,k])),1.e-7)
        with torch.no_grad():
            p[0,k]+=1.e-5
            a=agent.loss(x,y)
            p[0,k]-=2.e-5
            b=agent.loss(x,y)
            self.assertAlmostEqual(float((a-b)/2.e-5),float(p.grad[0,k]),places=7)
            order=torch.randperm(x.size(1))
            q,z,nom,sign=y
            self.assertAlmostEqual(float(agent.loss(x,y)),
                float(agent.loss(x[:,order],(q[:,:,order],z[:,:,order],nom,sign))),places=11)

    def test_restart(self):
        h=689122
        source=estimator(h)
        def create():
            return [new(h),new(h)]
        end=save(h,0,100,source,create())[1]
        data,before=save(h,0,60,source,create())
        models=create()
        for (m,o),(w,s) in zip(models,torch.load(BytesIO(data),weights_only=True)):
            m.load_state_dict(w)
            o.load_state_dict(s)
        after=save(h,60,100,source,models)[1]
        self.assertEqual(after['digests'],end['digests'])
        self.assertEqual(before['batches']+after['batches'],end['batches'])
        self.assertEqual(len(set(end['digests'])),2)


if __name__=='__main__':
    unittest.main()
