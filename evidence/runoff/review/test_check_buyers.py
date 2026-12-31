"""Masking and value tests independent of any saved learned parameter state."""
import unittest
import torch
if __package__:
    from . import check_buyers as b,check_credit as d
else:
    import check_buyers as b,check_credit as d


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.words,cls.ends,cls.table=b.design()

    def test_interventions(self):
        mask,val,common,actions,n=d.mask_plan(37)
        for i in range(100):
            withheld=set(val[i].tolist())
            prefix=set(common[i,:int(n[i])].tolist())
            rest=set(common[i].tolist())-prefix
            for j,a in enumerate(actions[i].tolist()):
                def used(t):
                    return {z for z in range(10,32) if mask[t,i,z]}
                self.assertEqual(used(0),prefix)
                self.assertEqual(used(1+j),prefix|{a})
                self.assertEqual(used(5+j),prefix|rest|{a})
                self.assertFalse(used(5+j)&withheld)

    def test_visibility(self):
        mask=d.mask_plan(3)[0][0]
        y=torch.arange(1,3201).float().reshape(100,32)
        x,g=d.state_input(y,mask,self.ends)
        poisoned=y.masked_fill(~mask,float('nan'))
        poisoned[:,:2]=float('nan')
        alt,h=d.state_input(poisoned,mask,self.ends)
        self.assertTrue(torch.equal(x,alt) and torch.equal(g,h))
        flipped,negative=d.state_input(-y,mask,self.ends)
        self.assertTrue(torch.equal(x,flipped) and torch.equal(g,-negative))
        changed=y.clone()
        changed[:,2]+=10
        self.assertFalse(torch.equal(x,d.state_input(changed,mask,self.ends)[0]))

    def test_blind(self):
        paid=torch.zeros(1,22,dtype=torch.bool)
        paid[0,:4]=True
        z=b.visible_pattern(self.ends,paid)
        self.assertEqual(z.shape,(1,22,6))
        self.assertTrue(torch.equal(z[0,:,3],paid[0].float()))
        self.assertEqual(int(z[0,:,4].sum()),0)
        self.assertTrue(torch.equal(z,b.visible_pattern(self.ends.flip(1),paid)[:,:,[0,2,1,3,4,5]]))

    def test_metric(self):
        p=torch.tensor([[0.,2.,6.,9.]])
        score=d.value(p,torch.zeros_like(p))
        self.assertAlmostEqual(float(score),(1+.75+.25*8/9)/4,6)
        self.assertTrue(torch.equal(score,d.value(-p,torch.zeros_like(p))))


if __name__=='__main__':
    unittest.main()
