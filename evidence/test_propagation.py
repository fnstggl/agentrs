import unittest
from lab.propagate import *
from lab.propagation_host import host,goals
from lab.propagation_trial import buy,graph_key

class Propagation(unittest.TestCase):
    def test_unseen(self):
        # Coefficient of two arises from evidence, outside the free choices.
        s=Space(3)
        for row in [(1,0,0,0),(0,1,0,-1),(0,0,1,2)]:
            s.add(row)
        self.assertEqual(s.fill(),[(0,-1,2)])
        s.add((1,1,1,0))
        self.assertFalse(s.fill())

    def test_model(self):
        for a in [(1,),(-1,0,0),(0,-1,2),(0,)*11]:
            w=list(range(3*len(a)))
            p=Program.load(emit(a,w).dump())
            for x in goals(7)[:10]:
                self.assertEqual(p.run(x+(0,))[-1],int(features(a,x)@w))

    def test_twins(self):
        x,y=[buy(host(101,k)) for k in ('renew','reverse')]
        self.assertEqual(x[1][:8],y[1][:8])
        self.assertEqual(x[2][0],y[2][0])
        self.assertNotEqual(x[1][:16],y[1][:16])
        a,b=[buy(host(101,k)) for k in ('keep','collision')]
        self.assertEqual(a,b)
        self.assertNotEqual(host(101,'keep')((1,1)),host(101,'collision')((1,1)))

    def test_refit(self):
        a,r,*_=buy(host(1001,'arrears'))
        h=refit(a,r[:16])
        self.assertEqual(graph_key(emit(a,h)),graph_key(emit(a,[-i for i in h])))
