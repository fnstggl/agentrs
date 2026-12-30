from unittest import TestCase
from collections import Counter
from random import Random
from lab.refine import solve,query,initial,predict,walk,infer,run,witnesses
from lab.stream_trial import sample
from lab.stream_session import build,fit,deploy
from lab.stream_verify import _verify_export

class Growth(TestCase):
    def test_controlled(self):
        a=([[0,0,0,0]],[0])
        b=([[1,0,0,0],[1,2,0,0],[2]*4],[0,0,1])
        d=[((1,),[0,0])]
        pairs=witnesses(a,[b],d,Counter())
        u,v,t,y,z=pairs[(0,1)]
        self.assertEqual((u,v,t),((),(0,),(1,)))
        self.assertEqual(list(walk(a[0],u))[-1],list(walk(a[0],v))[-1])
        self.assertNotEqual(y,z)

    def test_rollback(self):
        # A single visible symbol looks inert. It changes the effect of a
        # previously seen suffix. Two source states can no longer suffice.
        base=dict(graph=[[0,1,0,0],[0,1,1,1]],labels=[0,1])
        first=[([1,0],[0,1,0])]*8
        rows=first+[([2,1],[0,0,0])]
        g,_=infer(base,rows)
        self.assertGreater(len(g),2)
        self.assertEqual(predict((g,fit(g,rows)),[2,1]),(0,0,0))
        build(base,g,rows)
        _verify_export(deploy(g,rows),g,fit(g,rows),[[2,1]],True)

    def test_no_twin_clue(self):
        q=[]
        for kind in ('nest','escape','keep'):
            base,d,_=sample(555,kind)
            b,h=initial(base,d)
            q.append(query(solve(b,h,[],Counter()),d,Random(7),Counter()))
        self.assertEqual(q[0],q[1])
        self.assertEqual(q[0],q[2])

    def test_pilot(self):
        b,d,ask=sample(27001,'nest')
        g,data,events,bill=run(b,d,ask,27001)
        self.assertEqual(len(data),16)
        self.assertTrue(any(e.get('refuted') for e in events))
        self.assertEqual(g,infer(b,data)[0])
        self.assertEqual(len(g),7)
