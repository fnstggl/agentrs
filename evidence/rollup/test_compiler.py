import unittest
from random import Random
import numpy as np
from lab.rollup import build, predict, refit, trace, inputs, BINARY, UNARY


def expression(r):
    items = [0,1,2,3,4,5,r.randrange(6)]
    r.shuffle(items)
    changes = 2
    while len(items)>1 or changes:
        if changes and (len(items)==1 or r.randrange(len(items))==0):
            n = r.randrange(len(items))
            items[n] = [r.choice(UNARY), items[n]]
            changes -= 1
        else:
            n = r.randrange(len(items)-1)
            items[n:n+2] = [[r.choice(BINARY),*items[n:n+2]]]
    return items[0]


class Window(unittest.TestCase):
    def test_reset(self):
        x = np.array([[-3,-2,-3,1,2,0],[3,2,3,-1,-2,0]])
        lots = np.repeat(x[:,:,None],6,axis=2)
        for kind in UNARY:
            result = []
            for part in x:
                seq = []
                for i,v in enumerate(part):
                    frame = part[max(0,i-2):i+1]
                    prev = part[i-1] if i else 0
                    seq.append(dict(lag=prev,delta=v-prev,sum3=sum(frame),
                                    min3=min(frame),max3=max(frame))[kind])
                result.append(seq)
            tree = [kind,1]
            self.assertEqual(predict(build(tree).dump(),lots).tolist(),result)
            self.assertEqual(trace(tree,lots).tolist(),result)

    def test_program(self):
        r = Random(8149057)
        lots = np.random.default_rng(8149058).integers(-3,4,size=(25,13,6))
        for i in range(50):
            t = expression(r)
            vm = build(t)
            target = trace(t,lots)
            np.testing.assert_array_equal(predict(vm.dump(),lots),target)
            self.assertEqual(vm.run(inputs(lots)[0].tolist())[1::2], target[0].tolist())
            self.assertEqual(refit(vm.dump(),lots,-target)[1][1],0)

    def test_bounds(self):
        t = 0
        for j in range(6):
            t = ['add',t,j]
        rows = np.full((1,13,6),3)
        for block in (rows,-rows):
            tree = ['sum3',['sum3',t]]
            self.assertEqual(predict(build(tree).dump(),block)[0,-1],63*block[0,0,0])
        self.assertEqual(refit(build(0).dump(),rows,rows[:,:,0]*0)[0],1)

    def test_invalid(self):
        for tree in (-1,6,True,[],['lag',None],['lag',0,1],['lag',['lag',['sum3',1]]],
                     ['new',1],['sub',1],['min',False,3]):
            with self.assertRaises(ValueError):
                build(tree)
        with self.assertRaises(ValueError):
            inputs(np.ones((2,14,6),int))
