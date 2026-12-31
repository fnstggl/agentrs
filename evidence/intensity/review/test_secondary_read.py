"""Adversarial fixtures for channel restrictions and the late checkpoint."""
from collections import Counter
from copy import deepcopy
import unittest
import numpy as np
if __package__:
    from . import secondary_read as r
else:
    import secondary_read as r


class Secondary(unittest.TestCase):
    def test_channels(self):
        self.assertEqual(r.encode(r.m.BASE),[])
        for j,(k,d) in enumerate(r.editor.ATOMS[1:],1):
            sp=[[k,d,[1]*12],[0,0,[0]*12]]
            self.assertEqual(r.encode(sp),[j,0])
            sp[0][-1]=[-8]*12
            self.assertEqual(r.encode(sp),[j,0])
            other=r.twist([j,0])
            self.assertEqual(other[1],0)
            mode,delay=r.editor.ATOMS[other[0]]
            self.assertEqual(mode,{1:2,2:3,3:2}[k])
            self.assertEqual(delay,d%4+1)

    def test_no_extension(self):
        x=r.schedule('delay')
        t=dict(k='Motion',x=x,y=list(range(32)))
        other=dict(t,y=list(range(100,132)))
        orders=r.branches(t,other)
        self.assertEqual(orders['swap'][1][-8:],list(range(124,132)))
        self.assertEqual(orders['old'][1],list(range(16))*2)
        self.assertEqual(orders['last_old'][0][24:],x[16:24])
        self.assertEqual(orders['withheld'][1],list(range(16)))
        other['x']=x[::-1]
        with self.assertRaises(ValueError):
            r.branches(t,other)

    def test_reseal(self):
        g=611504
        x=r.schedule('delay')
        y=(r.m.expected(*r.device(g,'Motion'),x)+160*r.m.generator(g+1000000).standard_normal((32,8))).tolist()
        d=dict(g=g,k='Motion',x=x,y=y,bill=r.m.price(32),ok=True,cost=dict(cpu=0.,wall=0.,kib=1))
        def seal():
            d.update(sha=r.m.sha([x,y]),seals=[r.m.sha([x[:i+1],y[:i]]) for i in range(32)])
        seal()
        r.tape('delay',d)
        y[31][7]+=1
        seal()
        with self.assertRaisesRegex(ValueError,'measurement'):
            r.tape('delay',d)

    def test_changed_scores_and_message(self):
        x=r.schedule('recipient')
        rng=r.m.generator(249)
        y=rng.normal(500,200,(12,8)).tolist()
        theta=[rng.normal(size=(18,32)),np.zeros(32),rng.normal(size=(32,1))]
        sp,p=r.editor.solve(x,y,theta,Counter(),[2,9])
        for trace in p['path']:
            code=trace['sp']
            self.assertEqual(tuple(code[:2]),r.editor.ATOMS[[2,9][trace['side']]])
        q=deepcopy(p)
        q['path'][-1]['scores']='0'*64
        with self.assertRaisesRegex(ValueError,'proposal'):
            r.solve(x,y,theta,q,dict(sp=sp),[2,9],None,Counter())
        with self.assertRaisesRegex(ValueError,'message'):
            r.editor.solve(x,y,theta,Counter(),[2,9,7])
