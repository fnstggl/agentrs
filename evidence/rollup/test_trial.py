"""Exercise the real port and lock path on synthetic fixtures."""
import json
import unittest
from random import Random
from unittest.mock import patch
import numpy as np
from lab.rollup import trace, orientation
from work.route import canonical
from .source import port, systems
from .short import fixed
from .trial import draw,paired,rank,freeze,deploy,acquire


class Screen(unittest.TestCase):
    def test_contrast(self):
        bundle = paired(Random(18110))
        self.assertEqual(len(bundle),7)
        a = np.asarray(bundle[0])
        for j,b in enumerate(bundle[1:]):
            self.assertEqual(np.flatnonzero(np.any(a!=b,axis=0)).tolist(),[j])

    def test_library(self):
        rng = Random(20411)
        x = np.array([draw(rng) for _ in range(6)])
        for tree in (0,4,['lag',1],['delta',['min',0,2]],['sub',['max3',5],2]):
            target = -trace(tree,x)
            arms,bill = fixed(x,target)
            self.assertEqual(min(bill['losses'][-1]),0)
            self.assertEqual(bill['tried'],2340)
            self.assertLessEqual(bill['distinct'],2340)
            self.assertIn('fixed',arms)

    def test_rank(self):
        bank = dict(survivors=[1,2],costs=[0,0],signs=[1,-1])
        books,evt = rank(11880,8,bank)
        self.assertEqual(len(books),4)
        self.assertEqual([z['index'] for z in evt['ranked']],list(range(32)))
        bank['survivors'][1]=1
        bank['signs'][1]=1
        self.assertTrue(all(z['entropy']==0 for z in rank(11880,8,bank)[1]['ranked']))

    def test_early_lock(self):
        # Same prefix and different late replies must give identical early locks.
        def take(flip):
            ask = port(systems(202041)['keep'])
            count = 0
            def inspect(lot):
                nonlocal count
                count += 1
                return [v*(-1 if flip and count>16 else 1) for v in ask(lot)]
            def fit(x,y):
                sign,errors = orientation(np.asarray(x)[:,:,0],y)
                return 0,dict(survivors=[0],signs=[sign],costs=[min(errors)])
            with patch('rollup.trial.fit',fit):
                return json.loads(canonical(acquire(202041,inspect,'active')[0]))
        one,two = take(False),take(True)
        self.assertEqual(one['locks']['16'],two['locks']['16'])
        self.assertNotEqual(one['locks']['32']['prefix'],two['locks']['32']['prefix'])
        graph = freeze(0)
        grades = deploy(graph,16,one['x'],one['y'],one['x'],np.asarray(one['y']))
        self.assertEqual(grades['16']['complete'],32)
        graph['tree']=1
        with self.assertRaises(ValueError):
            deploy(graph,16,one['x'],one['y'],one['x'],np.asarray(one['y']))
