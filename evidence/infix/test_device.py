"""Test against independently parsed expressions outside the development sample."""
from itertools import product
from random import Random
import unittest
import numpy as np
from lab.integer_batch import run
from lab.infix import STYLE,build,results,orientation
from .host import word,OPENINGS,device,parse,draw
from .preflight import MEANINGS,probes,collision


class Expressions(unittest.TestCase):
    def test_isolated_and_composed(self):
        keys = list(range(21))
        rng = Random(32123)
        for style in STYLE:
            ref = build([style,keys])
            self.assertLessEqual(len(ref.ops),256)
            inputs = [word(v,(k,u)) for v,u,k in product(range(7),range(7),range(21))]
            for n in (2,3,5,12):
                inputs += [draw(rng,n) for _ in range(256)]
            values = results(ref.dump(),inputs)
            self.assertEqual(values.tolist(),[parse(style,keys,w) for w in inputs])
            for f in range(21):
                self.assertEqual(parse(style,keys,word(1,(f,5))),MEANINGS[f%7])

    def test_each_prefix(self):
        rng = Random(16200000)
        for style in STYLE:
            keys = rng.sample(range(21),21)
            machine = build([style,keys])
            x = [draw(rng,12) for _ in range(96)]
            z = run(machine,x)
            for w,v in zip(x,z):
                self.assertEqual(v.tolist(),[parse(style,keys,w[:n]) for n in range(1,len(w)+1)])

    def test_witness(self):
        keys = list(range(21))
        for style in ('priority','pending'):
            x = probes(keys)
            ask = device(style,keys,False)
            y = [ask(w) for w in x]
            self.assertEqual(y[2:],[1,1,6,1,3 if style=='pending' else 0,0])
            self.assertIsNotNone(collision(x,y))

    def test_limits(self):
        x = list(range(21))
        ask = device('pending',x,True)
        with self.assertRaises(ValueError):
            ask([0])
        for item in OPENINGS:
            ask(item)
        for bad in ([],[7],[1,154],[False],[1,5],[1]+[7]*6):
            with self.assertRaises(ValueError):
                ask(bad)
        for _ in range(30):
            self.assertEqual(ask([5]),1)
        with self.assertRaises(ValueError):
            ask([3])
        self.assertFalse(orientation(np.array([3]),[3])[0])
        with self.assertRaises(ValueError):
            build(['pending',x[:-1]+[21]])
