"""Adversarial and unit checks for the two supplemental readers."""
import unittest
import numpy as np
if __package__:
    from . import totals_read as a,center_read as b
else:
    import totals_read as a,center_read as b


class Checks(unittest.TestCase):
    def test_mask_direction(self):
        first=[({},240,.30)]
        second=[({},7,.55)]
        self.assertEqual(a.paired(first,second)[0],[1/4096])
        self.assertEqual(a.impact(first,second)['lost'],3)
        self.assertEqual(a.impact(first,second)['gained'],4)
        self.assertAlmostEqual(a.paired(second,first,True)[1],5)

    def test_mask_binding(self):
        gold=np.zeros((256,16),'u1')
        raw=a.c.sha(gold.tobytes())
        row=dict(mask='ff'*512,hits=4096,first=2048,tail=2048,prediction=raw,
                 head=0,feature=raw,ok=True,q=1.,floor=0)
        self.assertEqual(a.masks(row,gold,True).bit_count(),4096)
        row['mask']='fe'+row['mask'][2:]
        with self.assertRaises(ValueError):
            a.masks(row,gold,True)

    def test_center_ties(self):
        w=list(range(30))
        bnk=dict(mode=2,offers=[w,w],center=0,errors=[0,0],work=dict(picks=4,synthetic_votes=2048))
        self.assertEqual(b.vote(bnk,358729)['ties'],2)
        bnk['center']=1
        with self.assertRaises(ValueError):
            b.vote(bnk,358729)

    def test_calls(self):
        self.assertEqual(a.stamps('main','live'),[16,32])
        self.assertEqual(a.stamps('main','live-cold'),[32])
        self.assertEqual(a.stamps('service','final'),[32])
        self.assertEqual(a.stamps('service','retain'),[4,8,16,32])


if __name__=='__main__':
    unittest.main()
