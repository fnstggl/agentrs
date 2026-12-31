"""Calibration, old-state collisions and D01 checks on separate fixtures."""
import unittest
import numpy as np
from lab.integer_batch import Program
from . import grade,host,port
from .records import RULES,measure
from .compile import emit


def after(raw,w):
    vm=Program.load(raw)
    state=vm.initial
    for u in w:
        state,_=vm.step(state,u)
    return state


class PalletTest(unittest.TestCase):
    def test_reference(self):
        for k in RULES:
            d=host.device(305,k)
            raw=emit(host.reference(d))['raw']
            vm=Program.load(raw)
            for x,y in host.goals(305,k):
                z=grade.counts(raw,x)
                self.assertEqual((z+d[1]).tolist(),y)
                self.assertEqual(grade.counts(raw,x[::-1]).tolist(),z[::-1].tolist())
                for w,h in zip(x[:5],z.tolist()):
                    self.assertEqual(vm.run(w),h)
                    state=vm.initial
                    for u,(p,t,a) in zip(w,host.place(d[0],w),strict=True):
                        state,val=vm.step(state,u)
                        self.assertEqual(val,p)
                        self.assertEqual(list(state[:7]),t)
                        if k=='Keyed':
                            self.assertEqual(list(state[7:]),a)

    def test_ridges(self):
        # Equal crowns, different support at the right edge.
        old=emit([0,[]])['raw']
        r=port.BASE.copy()
        a=[r,[0,0,0,5,3,3,0,0],[0,0,0,3,3,5,0,0]]+[r]*9
        self.assertEqual(after(old,[10]),after(old,[20]))
        x=[[10,4],[20,4]]
        z=emit([2,a[1:]])['raw']
        self.assertEqual(grade.counts(z,x).tolist(),[[5,7],[5,9]])
        self.assertEqual(host.answer((a,0),x[0]),[5,7])
        self.assertEqual(host.answer((a,0),x[1]),[5,9])
        self.assertEqual(grade.counts(z,[[11,4]]).tolist(),[[5,9]])

    def test_keyed(self):
        r=port.BASE[:6]
        rows=[r+[1,1],r+[1,2]]+[r+[1,1]]*9
        z=emit([3,rows])['raw']
        self.assertEqual(after(z,[10])[:7],after(z,[20])[:7])
        self.assertNotEqual(after(z,[10])[7:],after(z,[20])[7:])
        self.assertEqual(grade.counts(z,[[10,14],[20,14]]).tolist(),[[4,8],[4,9]])
        self.assertEqual(grade.counts(z,[[20,4]]).tolist(),[[4,8]])
        self.assertEqual(grade.counts(z,[[20,18]]).tolist(),[[4,4]])

    def test_interaction(self):
        # At the middle contact the initial two-unit deficit takes both edits.
        got=[]
        for high,low in ((3,2),(5,2),(3,0),(5,0)):
            r=[[0,0,0,4,high,4,0,0],[0,low,0,4,4,4,0,0]]+[port.BASE]*9
            z=emit([2,r])['raw']
            got.append(int(grade.counts(z,[[10,20]])[0,1]))
        self.assertEqual(got,[8,8,8,9])

    def test_limits(self):
        for a in ([1,[]],[0,[port.BASE]*11],[3,[port.BASE]*11],
                  [2,[[1,1,1,5,4,4,0,0]]*11],[1,[[0,0,0,4,4,3,0,0]]*11]):
            with self.assertRaises(ValueError):
                emit(a)
        for w in [[0]*5,[0]*7,[120]*6,[True]*6,[-1]*6]:
            with self.assertRaises(ValueError):
                port.order(3,w)
        for w in ([[1]*17],[[False]],[[120]]):
            with self.assertRaises(ValueError):
                port.encode(w)
        z=emit([3,[[0,0,0,5,5,5,2,1]]*11])['raw']
        self.assertEqual(grade.counts(z,[[10]*16])[0,-1],95)

    def test_display(self):
        x=port.OPEN*8
        y=[host.answer(host.device(300,'Code'),w) for w in x]
        body,cost=measure(emit,[0,[]])
        t=dict(x=x,y=y,ok=True)
        self.assertEqual(grade.refit(body['raw'],x,y),(1,[0,0,0,96,0]))
        self.assertEqual(grade.one(t,dict(body,cost=cost),16,host.goals(300,'Keep'))['q'],0.)
        self.assertEqual(grade.one(t,dict(body,cost=cost),16,host.goals(300,'Code'))['q'],1.)
        with self.assertRaises(ValueError):
            grade.one(t,dict(body,cost=cost,raw=''),16,host.goals(300,'Keep'))
