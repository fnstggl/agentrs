import unittest
from dataclasses import replace
from lab.worlds.bench import Console,World,press,READ,HOME,STOP,bits


class Actions(unittest.TestCase):
    def test_public(self):
        box=Console(World(),cap=9)
        v=box.reset()
        self.assertEqual(len(v.items),9)
        self.assertEqual(len(v.items[0][1]),10)
        self.assertEqual([row[-1] for h,row in v.items if h>=6],[-1]*3)
        for a,cost,x in [(READ,30,0),(READ,30,0),(press(0),5,1),
                         (press(2),5,5),(HOME,20,0),(STOP,0,0)]:
            v,paid=box.step(a)
            self.assertEqual(paid,cost)
            self.assertEqual(tuple(row[-1] for h,row in v.items if h<6),bits(x,6))
            if a!=READ:
                self.assertTrue(all(row[-1]==-1 for h,row in v.items if h>=6))
        self.assertFalse(v.legal)
        with self.assertRaises(ValueError):box.step(READ)
        box.commit([0]*64)
        self.assertEqual(box.act(42),0)
        with self.assertRaises(ValueError):box.commit([1]*64)
        box.reset()
        with self.assertRaises(ValueError):box.act(42)
        self.assertEqual(box.step(STOP)[1],0)

    def test_budget(self):
        box=Console(World(),cap=2)
        box.reset()
        with self.assertRaises(ValueError):box.step(press(6))
        box.step(press(2))
        self.assertEqual(box.step(READ)[0].remaining,0)
        with self.assertRaises(ValueError):box.step(READ)
        self.assertFalse(Console(World(),cap=0).reset().legal)


class Twins(unittest.TestCase):
    def test_separable(self):
        from lab.worlds.pairs import twins,distance
        bindings=set()
        for seed in range(24):
            a,b=twins(seed)
            bindings.add(a.movement)
            self.assertEqual(Console(a).reset(),Console(b).reset())
            self.assertEqual(distance(a,b),2)
            self.assertIsNone(distance(*twins(seed,locked=True)))
        self.assertGreater(len(bindings),19)


    def test_lure(self):
        from lab.worlds.nuisance import variants,novelty
        a,b=variants(47)
        k=novelty(a)
        self.assertEqual(a.lamps(a.position(1<<k)),b.lamps(b.position(1<<k)))
        self.assertGreaterEqual(sum(x!=y for x,y in zip(a.lamps(a.base),a.lamps(a.position(1<<k)))),5)
        self.assertGreater(a.fees[-1],0)


    def test_compensation(self):
        from lab.worlds.coupled import actuators
        from lab.worlds.pairs import distance
        for n in (2,3):
            for seed in range(16):
                a,b=actuators(seed,n)
                self.assertEqual(distance(a,b),n+1)
                for m in range(64):
                    x=a.position(m)
                    if a.lamps(x)!=b.lamps(x):
                        self.assertGreaterEqual(m.bit_count(),n)
                        if m.bit_count()==n:
                            self.assertEqual((x^a.base).bit_count(),1)
                self.assertEqual(Console(a).reset(),Console(b).reset())


    def test_exceptions(self):
        from lab.worlds.exceptions import alternatives
        from lab.worlds.pairs import distance
        for k in range(12):
            groups=alternatives(k)
            self.assertEqual([distance(*g) for g in groups[:3]],[2,3,1])
            for a,b in groups[:3]:
                self.assertEqual(Console(a).reset(),Console(b).reset())
            a,b=groups[3]
            self.assertNotEqual(Console(a).reset(),Console(b).reset())


    def test_detect(self):
        from lab.probes import detect
        simple=World()
        noisy=replace(simple,movement=tuple((x^((x&1)<<2)) for x in range(64)))
        def trace(w,seq,drift=False):
            b=Console(w)
            v=b.reset()
            rows=[(a,b.step(a)[0]) for a in seq]
            return detect(v,rows,{0,1},drift)
        self.assertEqual(trace(simple,[press(0),READ]),[(0,2,False)])
        for s in ([press(0),press(2),READ],[press(0),STOP],[press(2),READ],
                  [press(0),HOME,READ]):
            self.assertFalse(trace(simple,s))
        self.assertEqual(trace(noisy,[press(0),press(2),READ]),[(0,3,True)])
        from lab.probes import necessary
        self.assertTrue(necessary(noisy,[press(0),press(2),READ],1,{0,1}))
        self.assertFalse(necessary(simple,[press(2),press(2),press(0),READ],1,{0,1}))
        self.assertFalse(trace(simple,[press(0),READ],True))
        self.assertEqual(trace(simple,[READ,press(0),READ],True),[(1,3,False)])
