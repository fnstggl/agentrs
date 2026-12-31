from random import Random
import unittest
from . import stars
from .buy import sequence,replay
from .host import evaluate,device,world
from .port import model,request,prices,pack_word,unpack
from lab.averaging import build,execute,refit
from lab.graph import Program
import numpy as np


def equivalent(v):
    return frozenset(frozenset(frozenset(v[i:i+3]) for i in range(j,j+9,3))
                     for j in range(0,27,9))


class TestMeter(unittest.TestCase):
    def test_protocol(self):
        r = Random(6941)
        u = [[r.randrange(8) for _ in range(27)] for _ in range(4)]
        v = pack_word(u)
        self.assertEqual(unpack(v),u)
        self.assertEqual(prices(32)['actions'],1216)
        self.assertRaises(ValueError,unpack,[v[1],v[0]]+v[2:])
        self.assertRaises(ValueError,request,u[:-1])
        self.assertRaises(ValueError,model,'carry',[1]*27)
        q = device((model('flat'),0))
        for _ in range(32):
            q(v)
        self.assertRaises(ValueError,q,v)

    def test_reconstruction(self):
        for i in range(20):
            cases = ['Drop','Carry'] if i>=3 else ['Flat','Flip','Tap','Drop','Carry']
            for name in cases:
                setup,flip = world(91100+i,name)
                d = sequence('stars',device((setup,flip)))
                a,b = stars.solve(d['x'],d['y'])
                self.assertLessEqual(b['used'],27)
                self.assertEqual(a['kind'],setup['kind'])
                if 'order' in a:
                    self.assertEqual(equivalent(a['order']),equivalent(setup['order']))
                else:
                    self.assertEqual(a,setup)
                for n in (16,24):
                    s,_ = stars.solve(d['x'][:n],d['y'][:n])
                    self.assertEqual(s['kind'],a['kind'])
                if i==0:
                    self.assertEqual(replay(dict(d,g=i,k=name),'stars')['actions'],0)

    def test_d01(self):
        r = Random(14190)
        x = [[[r.randrange(8) for _ in range(27)] for _ in range(5)] for j in range(3)]
        x += [[[7]*27]*5]
        for label in ('Flat','Flip','Tap','Drop','Carry'):
            spec,flip = world(90063,label)
            vm = build(**spec)
            self.assertEqual(Program.load(vm.dump()).dump(),vm.dump())
            z = execute(vm.dump(),x)
            truth = [evaluate((spec,flip),row) for row in x]
            self.assertEqual(refit(z,truth),flip)
            np.testing.assert_array_equal(7-z if flip else z,truth)
            for i,a in enumerate(x):
                self.assertEqual(z[i].tolist(),vm.run(pack_word(a))[8::9])
        self.assertEqual(refit(np.array([[1,1]]),[[1,6]]),0)

    def test_witness(self):
        flat = model('flat'),0
        drop = model('drop',list(range(27))),0
        carry = model('carry',list(range(27))),0
        a,b = stars.pulse(0,1,1),stars.pulse(0,3,1)
        self.assertEqual(evaluate(flat,[a,b]),[3,3])
        self.assertEqual(evaluate(drop,[a,b]),[3,2])
        self.assertEqual(evaluate(carry,stars.DIAGNOSTIC)[:2],[2,4])
        self.assertEqual(evaluate(drop,stars.DIAGNOSTIC)[:2],[2,3])

    def test_tap(self):
        for j in range(1,27):
            t = model('tap',tap=j)
            d = sequence('stars',device((t,j%2)))
            self.assertEqual(stars.solve(d['x'][:4],d['y'][:4])[0],t)

    def test_commitment(self):
        v = sequence('fixed',device(world(80871,'Carry')))
        v.update(g=1,k='Carry')
        v['log'][0]['before']=''
        self.assertRaisesRegex(ValueError,'nonidentity',replay,v,'fixed')
