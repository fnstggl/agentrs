"""Readback tests for fit objective, behavior, corrections and charges."""
import unittest
import numpy as np
if __package__:
    from .read_world import OPEN,lower,head,sha,simulate
    from .read_deploy import conditional,signature,score
    from .read_pool import options
else:
    from read_world import OPEN,lower,head,sha,simulate
    from read_deploy import conditional,signature,score
    from read_pool import options


class Audit(unittest.TestCase):
    def test_profile_alias(self):
        a=[3,[[2,0,1,3,4,5,1,1]]*11]
        b=[3,[[2,0,1,3,4,5,2,2]]*11]
        c=[3,[[2,0,1,3,4,5,2,1]]*11]
        self.assertEqual(signature(a),signature(b))
        self.assertNotEqual(signature(a),signature(c))
        self.assertNotEqual(lower(a)['sha'],lower(b)['sha'])

    def test_conditioned(self):
        x=[[4]*6]
        s=[0,[]]
        y=simulate(s,x)[0]
        self.assertEqual(conditional(s,x,y),0)
        y[0,0]+=1
        self.assertEqual(conditional(s,x,y),4)
        self.assertEqual(int(abs(simulate(s,x)[0]-y).sum()),1)

    def test_grade(self):
        bill=dict(cpu=1.,wall=1.,kib=20)
        model=lower([0,[]])|dict(cost=bill)
        y=simulate(model['s'],OPEN)[0]
        t=dict(x=OPEN,y=(y+2).tolist(),ok=True)
        truth=np.full(1792,6)
        raw=truth-2
        z=dict(artifact=model['sha'],prefix=sha([OPEN,t['y']]),
               fee=bill,execution=bill,head=2,hits=head(y,t['y'])[1],ok=True,
               feature=sha(raw.astype('<i2').tobytes()),prediction=truth.astype('<i2').tobytes().hex(),
               strata=[768,1024],exact=[64,64],q=1.)
        self.assertEqual(score(t,model,2,y,raw,truth,z),1792)
        for bad in (dict(head=-1),dict(fee=bill|dict(cpu=4.01)),dict(q=.9),
                    dict(prediction=z['prediction'][:-2]),dict(artifact='123'),dict(prefix='456')):
            with self.assertRaises(ValueError):
                score(t,model,2,y,raw,truth,z|bad)

    def test_menus(self):
        v=options(13)
        self.assertEqual(v.shape,(512,6))
        self.assertTrue(0<=v.min()<=v.max()<=119)
        self.assertTrue(np.array_equal(v,options(13)))
        self.assertFalse(np.array_equal(v,options(14)))


if __name__=='__main__':
    unittest.main()
