"""Mutation and boundary checks for the follow-up readers."""
from collections import Counter
import unittest
import numpy as np
if __package__:
    from . import follow_core as c,follow_choices as choice,follow_read as read
    from . import follow_service as service
else:
    import follow_core as c,follow_choices as choice,follow_read as read
    import follow_service as service

m=c.m


class Follow(unittest.TestCase):
    def test_updates(self):
        x=m.rng(470291).integers(30,size=(8,36))
        p=m.rng(1257).permutation(30).tolist()
        for mode in (2,3):
            z=c.passage(mode,p,x,range(64))
            self.assertTrue(np.array_equal(z[63],m.simulate([mode,p],x)))
            self.assertTrue(np.array_equal(z[0],m.simulate([mode+2,p],x)))
        word=np.array([[m.INDEX[e] for e in ((0,1),(1,2),(2,0))]])
        y=c.passage(2,list(range(30)),word,[0,1,2,4,63])
        self.assertEqual(y[:,0,2].tolist(),[0,0,1,0,1])

    def test_wire(self):
        p=list(range(30))
        self.assertEqual(read.fragments([1,[]]),0)
        for mode in (6,7):
            for slots in range(64):
                a=read.fragments([mode,p,slots])
                b=read.fragments([mode,p[::-1],slots])
                self.assertEqual(a,b)
                self.assertEqual(divmod(a-1,64),(mode-6,slots))
        self.assertEqual(choice.best_mask([0]*64,3),7)
        self.assertEqual(choice.best_mask([0]*64,0),0)
        with self.assertRaises(ValueError):
            read.fragments([7,p,65])

    def test_d01(self):
        g=999010
        judge=c.Judge(g,[0,[]],0,Counter())
        graph=dict(initial=[30],out=6,nodes=[['input'],['constant',0],['constant',1],
            ['write',0,0],['read',0],['compare',0,4],['select',5,2,1]])
        def issue(obj):
            raw=m.canonical(obj)
            return dict(sha=m.sha(raw),spec=[0,[]],raw=raw.decode(),bytes=len(raw),
                        nodes=7,cells=1,charge=7)
        z=issue(graph)
        judge.release(z,c.OPEN)
        with self.assertRaises(ValueError):
            judge.release(dict(z,sha='x'),c.OPEN)
        with self.assertRaises(ValueError):
            judge.release(dict(z,charge=8),c.OPEN)
        graph['nodes'][6]=['select',5,1,2]
        with self.assertRaises(ValueError):
            judge.release(issue(graph),c.OPEN)

    def test_bills(self):
        g=999020
        x=c.OPEN
        y=c.evidence([0,[]],1,x,g).tolist()
        t=dict(sha=m.sha([x,y]),x=x,y=y,orders=2,moves=52,replies=48,
               before=[m.sha([x[:j],y[:j],w]) for j,w in enumerate(x)])
        self.assertEqual(read.purchase(t,g,[0,[]],1,x),y)
        with self.assertRaises(ValueError):
            read.purchase(dict(t,moves=51),g,[0,[]],1,x)
        y[0][0]^=1
        with self.assertRaises(ValueError):
            read.purchase(dict(t,sha=m.sha([x,y])),g,[0,[]],1,x)
        self.assertEqual(c.orientation(np.array([[1,1]]),[[1,0]]),0)

    def test_reuse(self):
        t={'terminal':[[k]+[i]*30+[a,0] for k in (3,2)
                        for i,a in enumerate((5,1,1,3))]}
        self.assertEqual(choice.retain(t,2),{k:[[1]*30,[2]*30] for k in ('2','3')})
        a=read.shape(999020,True)
        self.assertEqual(a['actual'][:24],a['mutate'][:24])
        self.assertEqual(a['neutral'][-8:],a['mutate'][-8:])
        self.assertEqual(a['repeat'][:16],a['repeat'][16:])
        self.assertEqual(service.counters(c.OPEN,[[0]*24]*2),dict(n=2,errors=[46,44]))


if __name__=='__main__':
    unittest.main()
