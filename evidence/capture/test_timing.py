import unittest
import numpy as np
from .timing import evaluate,offers,choose,branch
from .host import port
from .control import acquire,streams
from .search import fit,support


class Timing(unittest.TestCase):
    def test_rewards(self):
        mass = [3,1,2]
        z = np.array([[1,-1],[1,-1],[1,2]])
        y = np.array([[[0],[0],[1]],[[0],[1],[1]],[[0],[0],[0]]])
        r = evaluate(y,z,mass)
        self.assertEqual(r['before'],10)
        self.assertEqual(r['value'],2)
        self.assertEqual([q['utility'] for q in r['events']],[10,10,12])
        self.assertEqual(r['entropy'],2)

    def test_prefix(self):
        g,k = 727885,'copy'
        tape,_ = acquire(port(g,k),'paired',*streams(g,'paired'),fit)
        a = offers(g,tape['x'][15])
        p,_ = choose(tape['x'][:15],tape['y'][:15],a,support)
        self.assertEqual(len(p['events']),32)
        for method in ('late','value','blind','repeat','original'):
            c,_ = branch(g,k,method,tape,a,p,support,fit)
            self.assertEqual(c['x'][:15],tape['x'][:15])
            self.assertEqual(c['y'][:15],tape['y'][:15])
            if method=='repeat':
                self.assertEqual(c['y'][16:],c['y'][:16])
            if method=='late':
                self.assertEqual(c['x'][:24],tape['x'][:24])
            if method=='original':
                self.assertEqual(c['y'],tape['y'])
                self.assertEqual(c['purchases'],0)
