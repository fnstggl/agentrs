"""Synthetic tests of paired initialization, held offers and replacement signs."""
from copy import deepcopy
from collections import Counter
import unittest
import numpy as np
if __package__:
    from . import bind_read as q
else:
    import bind_read as q


class Receiver(unittest.TestCase):
    def setUp(self):
        self.x=q.sec.schedule('recipient')
        self.y=q.m.generator(512).normal(500,140,(12,8)).tolist()

    def test_layout(self):
        self.assertEqual(len(set(q.SLOTS)),91)
        one=q.initialize(self.x,self.y,[12,7])
        self.assertEqual(q.sec.encode(one['sp']),[12,7])
        self.assertEqual(len(one['loss']),3)
        self.assertEqual(len(one['path']),16)
        corrupt=deepcopy(one)
        corrupt['loss'][0]+=1.e-6
        with self.assertRaisesRegex(ValueError,'losses'):
            q.verify_initializer(corrupt,one)
        with self.assertRaisesRegex(ValueError,'packet'):
            q.initialize(self.x,self.y,[0,1,2])

    def test_pair_credit(self):
        a=q.m.BASE
        b=[[1,2,[3]*12],[3,4,[-2,1]*6]]
        stats=Counter()
        x=q.profile(self.x,self.y,a,stats)
        y=q.profile(self.x,self.y,b,stats)
        z={'true':y[0][0]-x[0][0],'shift':x[0][0]-y[0][0]}
        delta,scores=q.scores(x[0],y[0],z,96)
        obj=dict(left=a,right=b,before=x[0][1],after=y[0][1],scores=scores,delta=delta.tolist())
        args=(dict(sp=a,raw='a'),dict(sp=b,raw='b'),z,x,y,96,stats)
        d=q.compare(obj,*args)
        self.assertFalse(d['true'])
        self.assertTrue(d['shift'])
        obj['scores']['sse']+=.001
        with self.assertRaisesRegex(ValueError,'differences'):
            q.compare(obj,*args)

    def test_tie(self):
        a=q.m.BASE
        theta=dict(true=np.ones(30),shift=np.zeros(30))
        stats=Counter()
        p=q.profile(self.x,self.y,a,stats)
        delta,scores=q.scores(p[0],p[0],theta,96)
        self.assertEqual(set(scores.values()),{0})
        log=dict(left=a,right=a,before=p[0][1],after=p[0][1],
                 scores=scores,delta=delta.tolist())
        base=dict(sp=a,raw='z')
        choices=q.compare(log,base,base,theta,p,p,96,stats)
        self.assertFalse(any(choices.values()))

    def test_exchange(self):
        a=q.m.BASE
        b=a[::-1]
        stats=Counter()
        l=q.profile(self.x,self.y,a,stats)
        r=q.profile(self.x,self.y,b,stats)
        for i in (0,1):
            np.testing.assert_allclose(l[i][0],r[i][0],atol=1.e-9)
        self.assertEqual(q.grade.identity(a),q.grade.identity(b))
