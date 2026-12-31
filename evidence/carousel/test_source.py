"""No development responses used. Scalar, batch, collision, cost and boundary tests."""
import unittest
import numpy as np
from lab.integer_batch import Program,run
from . import host,port
from .compile import emit
from .records import RULES


def program(d):
    return Program.load(emit(host.reference(d))['raw'])


class TestCarousel(unittest.TestCase):
    def test_reference(self):
        for k in RULES:
            d=host.device(607,k)
            vm=program(d)
            for words,y in host.goals(607,k):
                x=port.encode(words)
                z=run(vm,x)
                self.assertEqual(((z[:,-1]+d[2])%7).tolist(),y)
                self.assertEqual(run(vm,x[::-1])[::-1].tolist(),z.tolist())
                for w,u,t in zip(words[:6],x.tolist(),z.tolist()):
                    self.assertEqual(vm.run(u),t)
                    state=vm.initial
                    for j,a in enumerate(u,1):
                        state,_=vm.step(state,a)
                        pos,b=host.motion(d,w[:j])
                        self.assertEqual(state[:6],tuple(pos))
                        if k=='Dwell':
                            self.assertEqual(state[6:],tuple(b))

    def test_address_does_not_move(self):
        for k in RULES:
            d=host.device(608,k)
            vm=program(d)
            state=vm.initial
            for c in (2,3,0,1,7):
                future={vm.step(state,c+8*p)[0] for p in range(13)}
                self.assertEqual(len(future),1)
                state=future.pop()

    def test_delayed_binding(self):
        rows=[[0,i]+[0]*6 for i in (1,-1,0,0,0,0)]
        a,b=[0,0,0,1,1,0],[0,0,1,0,1,0]
        readings=[]
        for k in RULES[2:]:
            d=(rows,k,0)
            vm=program(d)
            x=port.encode([a,b])
            ans=[host.answer(d,w) for w in (a,b)]
            self.assertEqual(run(vm,x)[:,-1].tolist(),ans)
            readings.append(ans)
        # The first window contains both positions either way.
        self.assertEqual(readings,[[2,2]]*3)
        for k in RULES[2:]:
            d=(rows,k,0)
            words=[v[:-1]+[1] for v in (a,b)]
            val=[host.answer(d,w) for w in words]
            self.assertEqual(run(program(d),port.encode(words))[:,-1].tolist(),val)
            self.assertEqual(val,[3,2] if k=='Dwell' else [2,2])

    def test_alias_and_later_revelation(self):
        rows=[[0]+[i]*7 for i in (-1,-1,-1,1,1,1)]
        def locations(n):
            return [sorted(host.motion((rows,k,0),[1]*n)[0]) for k in RULES[2:]]
        for n in range(8):
            self.assertEqual(len(set(map(tuple,locations(n)))),1)
        self.assertNotEqual(locations(8)[0],locations(8)[1])
        self.assertNotEqual(locations(9)[0],locations(9)[2])

    def test_limits(self):
        for w in ([0]*5+[13],[0]*4+[8,0],[False]+[0]*5,[-1]+[0]*5,[0]*7):
            with self.assertRaises(ValueError):
                port.order(4,w)
        for s in ([3,[[0]*7]*6],[0,[[2]*7]*6],[2,[[0]*7]*5]):
            with self.assertRaises(ValueError):
                emit(s)
        for j,w in enumerate(port.OPEN):
            port.order(j,w)
