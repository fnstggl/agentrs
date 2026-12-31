"""Synthetic law, leakage, paired target and derivative challenges."""
import unittest
import torch

if __package__:
    from . import practice_check as p
else:
    import practice_check as p


class Challenges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.data = p.tensors([p.episode(i) for i in range(50000,50020)])

    def test_hard_projection(self):
        # Saturating one clause in each stream gives an exact one-clause machine.
        logits = torch.full((2,len(p.TERMS),2),-1000.)
        first,second = (2,1,3,1),(0,1,1,0)
        logits[:,p.TERMS.index(first),0] = 1000.
        logits[:,p.TERMS.index(second),1] = 1000.
        questions = p.fields(torch.arange(8448).expand(2,-1))
        pred,diff,_ = p.projection(logits,torch.tensor([[-1000.],[1000.]]),questions,2)
        target = torch.tensor([p.answers([first],[second],c) for c in range(8448)]).T
        self.assertTrue(torch.equal(pred,target))
        self.assertTrue(torch.equal(diff,torch.abs(target-target.flip(0))))
        self.assertGreater(diff.sum().item(),0)

    def test_no_target_or_other_side(self):
        theta = p.initialize()
        x,y,z = self.data
        with torch.no_grad():
            baseline = p.objective(theta,'live',self.data)
            tail = p.objective(theta,'live',(x,y,1-z))
            for i in (3,4):
                self.assertTrue(torch.equal(baseline[i],tail[i]))
            changed = y.clone()
            changed[1::2] = 1-y[1::2]
            live = p.objective(theta,'live',(x,changed,z))
            self.assertTrue(torch.equal(live[3][::2],baseline[3][::2]))
            self.assertFalse(torch.equal(live[3][1::2],baseline[3][1::2]))
            for a,b in zip(p.process(theta,'blind',x,y),p.process(theta,'blind',x,1-y)):
                self.assertTrue(torch.equal(a,b))
            for a,b in zip(p.process(theta,'live',x,y),p.process(theta,'live',x[:,:14],y)):
                self.assertTrue(torch.equal(a,b))

    def test_paired_rotation(self):
        z = self.data[2]
        labels,change = p.targets('shuffled',z)
        for j in range(len(z)):
            i = (j+20)%len(z)
            self.assertTrue(torch.equal(labels[j],z[i]))
            self.assertTrue(torch.equal(change[j],z[i,8:]!=z[i^1,8:]))
        f = p.episode(90000)
        f['observed'][0][3] ^= 1
        with self.assertRaisesRegex(ValueError,'prefix'):
            p.tensors([f])

    def test_gradient(self):
        x,y,z = self.data
        fixture = x,y.double(),z.double()
        initial = [v.detach().double().requires_grad_() for v in p.initialize()]
        direction = [torch.sin(torch.arange(v.numel(),dtype=v.dtype)+j).view_as(v)
                     for j,v in enumerate(initial)]
        size = sum(d.square().sum() for d in direction).sqrt()
        direction = [d/size for d in direction]
        h = 1e-5
        for mode in ('live','answer','blind','single','shuffled'):
            loss = p.objective(initial,mode,fixture)[0]
            grad = torch.autograd.grad(loss,initial)
            tangent = sum((g*d).sum() for g,d in zip(grad,direction))
            with torch.no_grad():
                def endpoint(step):
                    weights = [v+d*step for v,d in zip(initial,direction)]
                    return p.objective(weights,mode,fixture)[0]
                result = (endpoint(h)-endpoint(-h))/(2*h)
            self.assertAlmostEqual(result.item(),tangent.item(),delta=2e-8,msg=mode)


if __name__=='__main__':
    unittest.main()
