from dataclasses import replace
import unittest
from lab.oracle import plan,tree,support
from lab.worlds.pairs import twins
from lab.worlds.exceptions import alternatives
from lab.worlds.coupled import actuators
from lab.worlds.nuisance import variants,novelty
from lab.worlds.bench import STOP,READ,HOME,press,World
from lab.worlds.pairs import motion


class Information(unittest.TestCase):
    def test_exact(self):
        for i in (1,2,3):
            for ws in [twins(19),twins(2,locked=True),actuators(103),variants(47),
                       *alternatives(43)[:3]]:
                value,optimal=plan(ws,i)
                ref,actions=tree(ws,i)
                self.assertAlmostEqual(value,ref)
                self.assertEqual(optimal,actions)

    def test_costs(self):
        ws=twins(75)
        self.assertEqual(plan(ws,1),(.5,{STOP}))
        self.assertAlmostEqual(plan(ws,2)[0],.965)
        self.assertEqual(plan(twins(10,locked=True),4),(.5,{STOP}))
        self.assertEqual(plan(tuple(replace(w,fees=(5,520,20)) for w in ws),4),(.5,{STOP}))
        self.assertAlmostEqual(plan(actuators(41),3)[0],.96)
        self.assertAlmostEqual(plan(actuators(41,3),4)[0],.955)
        a,b,c,d=alternatives(13)
        groups=[plan(ws,3)[1] for ws in (a,b,c,d[:1])]
        self.assertEqual([len(g) for g in groups],[2,4,1,1])
        self.assertFalse(groups[0]&groups[1])
        self.assertEqual(groups[2:],[{READ},{STOP}])
        with self.assertRaises(ValueError):plan(d,3)
        w=variants(47)
        self.assertNotIn(press(novelty(w[0])),plan(w,3)[1])

    def test_hidden_bindings(self):
        # Three live buttons, any two of them have to produce both gaps.
        from itertools import permutations
        from lab.worlds.bench import direct,circuit
        f=circuit(lambda x: (x&1)&((x>>2)&1))
        laws=[(direct(4)^delta,direct(0),direct(2)) for delta in (0,f)]
        worlds=[]
        for order in permutations((0,2,5)):
            mapping=tuple(sum(((m>>j)&1)<<k for j,k in enumerate(order)) for m in range(64))
            worlds.extend(World(laws=l,movement=mapping,rows=(0,2,8,10,16,18,24,26)) for l in laws)
        # Stop after one bad press or after the second fails. Pay for a sample
        # only in the one third of branches in which it can reveal the law.
        self.assertAlmostEqual(plan(tuple(worlds),3)[0],(.495+.490+.960)/3)
        self.assertAlmostEqual(plan(tuple(worlds[:2]),3)[0],.96)
        self.assertAlmostEqual(plan(tuple(worlds),4)[0],(.96+2*.955)/3)
        self.assertAlmostEqual(tree(tuple(worlds),3)[0],plan(tuple(worlds),3)[0])
        high=tuple(replace(w,fees=(5,210,20)) for w in worlds)
        self.assertAlmostEqual(plan(high,3)[0],(.495+.490+.780)/3)
        dear=tuple(replace(w,fees=(5,480,20)) for w in worlds)
        self.assertEqual(plan(dear,3),(.5,{STOP}))
        self.assertAlmostEqual(plan(dear[:2],3)[0],.51)
        self.assertAlmostEqual(plan(high[:2],3)[0],.78)


    def test_goals(self):
        from lab.twins import change_goal
        from lab.worlds.bench import Console
        for seed in range(32):
            ws,changed,neutral=change_goal(seed)
            v=Console(ws[0]).reset()
            for group in (changed,neutral):
                q=Console(group[0]).reset()
                self.assertEqual(replace(q,goal=v.goal),v)
                self.assertNotEqual(q.goal,v.goal)
            sets=[plan(x,2)[1] for x in (ws,changed,neutral)]
            self.assertFalse(sets[0]&sets[1])
            self.assertEqual(sets[0],sets[2])


    def test_full_prior(self):
        from lab.worlds.pairs import unknown
        from lab.worlds.exceptions import mixed
        ws=tuple(unknown(75))
        self.assertEqual(len(ws),1440)
        score,opts=plan(ws,2)
        self.assertAlmostEqual(score,.495+.47/3)
        self.assertEqual(len(opts),6)
        ws=tuple(mixed(13))
        for k in (1,2,3):
            v,a=plan(ws,k)
            q,b=tree(ws,k)
            self.assertAlmostEqual(v,q)
            self.assertEqual(a,b)
        pair=twins(17)
        self.assertAlmostEqual(plan(pair,1,list(range(64))*2)[0],5/7)
        free=tuple(replace(w,fees=(0,0,0)) for w in pair)
        self.assertEqual(plan(free,2)[0],1.)
