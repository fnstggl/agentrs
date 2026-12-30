"""Arithmetic, delayed update and mutated-record checks."""
from fractions import Fraction
import unittest
import numpy as np

if __package__:
    from . import thermal_review as r
else:
    import thermal_review as r


class ZoneReview(unittest.TestCase):
    def test_all_rounding(self):
        self.assertEqual(list(r.ROUND),[round(Fraction(i,8)) for i in range(-64,65)])

    def test_shared_delay(self):
        # Two positive commands in zone zero send its state to two then four.
        # At the following frame two recipients round one or a half to one or zero.
        w=[1,1,2,2,3,3,4,4]
        x=[1]+[0]*7
        tape=[[x,x,[0]*8]]
        code=(np.asarray(tape)+1)@(3**np.arange(8))
        for lag,want in ((0,[2,4,6]),(1,[2,4,3])):
            g=[row[:] for row in r.OLD]
            g[1]=[0,3,lag]
            g[2]=[0,3,lag]
            source=r.program(g,w)
            outputs,_,cells=r.run(source,code)
            self.assertEqual(cells,8+lag)
            self.assertEqual(outputs[0].tolist(),want)
            self.assertEqual(r.simulate([g],w,tape)[0,0].tolist(),want)

    def test_limit_code_is_one_event(self):
        receipt=r.archive(7)[0][1]["paths"]["fixed"]["solves"]["16"]["join"]
        self.assertEqual(receipt["stopped"],4)
        self.assertEqual(r.join_status(receipt)["join_stops"],1)

    def test_likelihood_support(self):
        err=np.array([[[0,0]],[[1,-1]],[[2,0]],[[3,0]]])
        noisy=r.fitted_loss(err,True)
        self.assertTrue(np.allclose(noisy,[0,2*np.log(1.5),np.log(6),1_000_009]))
        self.assertEqual(r.fitted_loss(err,False).tolist(),[0,1_000_002,1_000_004,1_000_009])

    def test_first_reading(self):
        for j in (False,True):
            group=r.archive(0)[0]
            left,right=group[int(j)*4:int(j)*4+2]
            for buyer in r.BUYERS:
                a,b=(q['paths'][buyer]['paid'][0] for q in (left,right))
                self.assertEqual(a,b)

    def test_commitment_tamper(self):
        item=r.archive(0)[0][2]
        path=item['paths']['feedback']
        path['session']['commits'][0]['seal']='0'*64
        with self.assertRaisesRegex(ValueError,'commitment'):
            r.acquisition(r.commands(0)[0],path['paid'],item['weights'],False,
                          'feedback',path['session'])

    def test_misreported_interaction(self):
        item=r.archive(0)[0][2]
        p=item['paths']['fixed']
        p['opportunity']['interaction'][0]+=1
        with self.assertRaisesRegex(ValueError,'later utility'):
            r.proposals(p['paid'],item['weights'],False,p)

    def test_measured_error_tamper(self):
        item=r.archive(0)[0][4]
        item['paths']['fixed']['paid'][0][1][3]+=1
        w,c=r.conditions(0)
        with self.assertRaisesRegex(ValueError,'paid receipts'):
            r.verify(item,w,*c['mix'],*r.commands(0),r.disturbances(0,True))


if __name__=='__main__':
    unittest.main()
