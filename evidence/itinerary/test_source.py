import unittest
import numpy as np
from lab.integer_batch import Program,run
from . import port,host,buy
from .compile import emit
from .records import RULES,DESIGNS


class Protocol(unittest.TestCase):
    def test_performance(self):
        for g in [995231,995232,995233]:
            for k in RULES:
                d=host.device(g,k)
                s=host.reference(d)
                v=emit(s)
                p=Program.load(v['raw'])
                x,y=host.goals(g,k)
                a=run(p,port.stream(x))[:,-1]
                np.testing.assert_array_equal((a+d['offset'])%4,y)
                t=buy.buy(g,k,DESIGNS[g%3])
                f=run(p,port.paid(t['x']))[:,-1].reshape(-1,2)
                np.testing.assert_array_equal((f+d['offset'])%4,t['y'])

    def test_witness(self):
        g=995230
        a,b=[host.device(g,k)for k in RULES[-2:]]
        for i in range(2):
            self.assertEqual(host.answer(a,port.info(i)),host.answer(b,port.info(i)))
        self.assertEqual(host.answer(a,port.pulse()),[0,1])
        self.assertEqual(host.answer(b,port.pulse()),[2,2])
        variant=[[0]+port.IDENTITY,[0]+[3]*24]
        memoryless=Program.load(emit([0,[]])['raw'])
        for law in (a,b):
            p=Program.load(emit(host.reference(law))['raw'])
            u,v=port.stream([port.info(0),variant]).tolist()
            self.assertEqual(memoryless.run(u)[-1],memoryless.run(v)[-1])
            self.assertNotEqual(p.run(u)[-1],p.run(v)[-1])

    def test_format(self):
        with self.assertRaises(ValueError):
            emit([1,[1]])
        with self.assertRaises(ValueError):
            port.order(1,port.pulse())
        with self.assertRaises(ValueError):
            port.page([4]*25)
