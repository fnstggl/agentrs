import unittest
from lab.partition import stump,stats,winner,Policy
from lab.worlds.pairs import twins
from lab.worlds.bench import Console,press

class Fit(unittest.TestCase):
    def test_learns(self):
        x=[[0,0],[1,0],[0,1],[1,1]]
        for j in range(2):
            tree=stump(x,[a[j] for a in x])
            self.assertEqual([winner(tree,a) for a in x],[a[j] for a in x])

    def test_observation(self):
        c=Console(twins(10978)[0],3)
        v=c.reset()
        z=stats(v,v,None)
        p,_=c.step(press(1))
        self.assertNotEqual(z,stats(v,p,None))
        self.assertNotEqual(z,stats(v,v,1))
        self.assertEqual(z,stats(v,v,None))
