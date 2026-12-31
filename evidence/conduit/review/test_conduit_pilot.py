"""Falsification fixtures independent of any measured installation."""
from collections import Counter
import unittest
import numpy as np
if __package__:
    from . import conduit_pilot_read as p
else:
    import conduit_pilot_read as p
c=p.c


def fixture():
    graph=dict(initial=[0,0],nodes=[['input'],['read',0],['read',1],['gather',1,[1,2,0]],
        ['write',0,3],['constant',0],['compare',1,5],['gather',0,[j%2 for j in range(1024)]],
        ['select',6,7,2],['write',1,8]],out=8)
    raw=c.dump(graph)
    return dict(raw=raw.decode(),sha=c.sha(raw),spec=[0,[0]])


class Checks(unittest.TestCase):
    def test_route(self):
        for perm in (list(range(30)),list(reversed(range(30)))):
            paths=c.routes(tuple(perm))
            self.assertEqual(len(set((paths[0]+paths[1]).tolist())),96)
            for mask in paths.sum(0):
                self.assertEqual(int(mask).bit_count(),5)
            full=paths[0]+paths[1]
            self.assertTrue(c.feature([1,perm],full[:,None]).all())
            four=full&(full-1)
            self.assertFalse(c.feature([1,perm],four[:,None]).any())
            paired=paths.T
            expected=c.feature([2,perm],paired)
            self.assertTrue(expected[:,1].all())
            self.assertFalse(expected[:,0].any())
            self.assertFalse(c.feature([1,perm],paired).any())

    def test_histories(self):
        spec=[2,list(range(30))]
        end=(1<<12)|(1<<18)|(1<<24)
        x=np.array([[0,end],[65,end]])
        truth=c.feature(spec,x)
        self.assertEqual(truth.tolist(),[[0,0],[0,1]])
        # The same two halves routed via mismatched tracks are insufficient.
        self.assertEqual(c.feature(spec,[[65,end<<2]]).tolist(),[[0,0]])
        self.assertEqual(c.instant_floor(x,truth),1)
        self.assertEqual(c.feature([3,[30,1,0]],x).tolist(),[[0,0],[0,1]])
        self.assertEqual(c.feature([3,[12,1,0]],x).tolist(),[[0,1],[0,1]])

    def test_alias(self):
        # Rotate every track by one. Timing and all reachable paths survive.
        rotated=[6*i+(j+2)%6 for i in range(5) for j in range(6)]
        for mode in (1,2):
            original=[mode,list(range(30))]
            alias=[mode,rotated]
            self.assertEqual(p.offers.routes.equivalence(original,alias),(True,96))
            self.assertNotEqual(alias,original)
            self.assertEqual(p.offers.routes.equivalence(original,[3-mode,rotated]),(False,0))

    def test_count(self):
        one=[1]+[0]*29
        two=[0,1]+[0]*28
        variant=[4,[one,two,[2,1]]]
        self.assertEqual(c.feature(variant,[[1,2],[0,2],[2,2]]).tolist(),[[0,1],[0,0],[0,0]])
        with self.assertRaisesRegex(ValueError,'counts'):
            c.feature([4,[one,two,[1]]],[[1,2]])

    def test_collision(self):
        y=np.array([1,0,0,0],dtype=np.uint8)
        f=np.array([0,0,0,1],dtype=np.uint8)
        self.assertEqual(c.fit(f,y),0)
        self.assertEqual(c.floors(f,y),(1,2))

    def test_population(self):
        q=c.population()
        self.assertEqual(sum(q['prefix']),2**12)
        self.assertEqual(sum(q['suffix']),2**18)
        self.assertEqual(q['error'],[3750838407,17179869184])
        self.assertLess(q['limit'],.79)

    def test_bytecode(self):
        obj=fixture()
        x=np.array([[0,1,1024,c.FULL],[5,6,7,8]])
        f=p.batch(p.validate(obj),x,obj['spec'],Counter())
        self.assertTrue(np.array_equal(f,x%2))
        with self.assertRaisesRegex(ValueError,'route'):
            p.batch(p.validate(obj),x,[0,[10]],Counter())
        with self.assertRaisesRegex(ValueError,'artifact'):
            p.validate(dict(obj,sha='wrong'))

    def test_resealed(self):
        x=c.OPEN+[[c.FULL]*8]*30
        g=910073
        k='Through'
        y=c.actual(g,k,x).tolist()
        v=dict(g=g,k=k,x=x,y=y,moves=832,replies=256,bits=7680,sha=c.sha([x,y]),cost=dict(cpu=.1,wall=.1,kib=5),ok=True)
        p.tape(v)
        y[0][4]^=1
        with self.assertRaisesRegex(ValueError,'responses'):
            p.tape(dict(v,sha=c.sha([x,y])))
