"""Independent control cases for the retained-bank head and coverage calculations."""
import unittest
from unittest.mock import patch
import numpy as np

if __package__:
    from . import schedule_coverage as s
else:
    import schedule_coverage as s


class Checks(unittest.TestCase):
    def test_heads(self):
        rng=np.random.default_rng(2294743)
        for n in (16,32):
            x=rng.integers(0,2,(52,14*n),dtype=np.uint8)
            x[0]=0
            x[1]=1
            a=rng.integers(0,2,(52,3072),dtype=np.uint8)
            y=np.tile(np.array([0,1],np.uint8),7*n)
            z=rng.integers(0,2,3072,dtype=np.uint8)
            for q in (y,y^1,x[3],x[4]^1):
                errors=s.mistakes(x,q,a,z)
                for expected,u,v in zip(errors,x,a,strict=True):
                    head=s.r.head(u.tobytes(),q.tobytes())
                    self.assertEqual(expected,sum(p!=t for p,t in zip(s.r.classify(head,v),z)))

    def test_hindsight_and_corruption(self):
        rng=np.random.default_rng(86647)
        x=s.h.OPEN+rng.integers(1,25,size=(30,14)).tolist()
        z=rng.integers(1,25,size=(128,24)).tolist()
        truth=s.h.model('reserve',s.h.PAIRS[:24])
        def materialize(w):
            return dict(x=w,y=[list(s.h.display(s.h.play(row,truth),1)) for row in w])
        tape=dict(materialize(x),sha='a')
        goal=materialize(z)
        record=dict(bank=[[1,0,0,s.bank.CODES[:24]]],best=0,main=0,alt=0)
        pick=dict(sha='a',log={'16':record,'32':record})
        eligible=dict(q=1.,ok=True)
        grades={'16':eligible,'32':eligible}
        report=dict(sha='a',arms={'real':grades,'real-cold':{'32':eligible}})
        with patch.object(s.h,'world',return_value=(truth,1)):
            def verify():
                return s.inspect((0,'Reserve'),tape,goal,pick,report,'real')
            entries=verify()
            self.assertEqual(set(entries),set(s.CAPS))
            for entry in entries.values():
                self.assertEqual(entry['exact'],[0])
                self.assertEqual(entry['errors'],[0])
            eligible['q']=0.
            with self.assertRaisesRegex(ValueError,'deployed loss'):
                verify()
            eligible['q']=1.
            record['bank'][0][2]=1
            with self.assertRaisesRegex(ValueError,'paid errors'):
                verify()

    def test_controls(self):
        controls={k:{'sha':'a'} for k in ['fit','grades','paid']}
        self.assertFalse(s.inspect((0,'Route'),controls['paid'],{},controls['fit'],
                                   controls['grades'],'real'))
        with self.assertRaisesRegex(ValueError,'record'):
            s.inspect((0,'Route'),{'sha':'b'},{},controls['fit'],controls['grades'],'real')


if __name__=='__main__':
    unittest.main()
