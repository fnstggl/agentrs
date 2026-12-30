"""Mechanism fixtures independent of the two rack panels."""
import unittest,json
from random import Random
from itertools import product
from lab.graph import Program
from lab.logic_basis import discover,emit,refit,support,rebase


def apply(s,a):
    p,q,r,t,u,v=s
    if a<2:
        return (q,r,t,u,v,a)
    if a==2:
        return (q ^ t ^ v, u if p else r, t, p, v, r)
    return (v, p, (p & q) ^ (r | t), u, t, q)


def truth(w):
    s=(0,)*6
    for a in w:
        s=apply(s,a)
    return s


def measure(w):
    return truth(w)[0]


def whole(raw,j):
    p=Program.load(raw)
    queue=[((0,)*6,p.initial)]
    seen=set(queue)
    for s,x in queue:
        for a in range(4):
            y,b=p.step(x,a)
            if b!=s[j]:
                return False,len(seen)
            pair=apply(s,a),y
            if pair not in seen:
                seen.add(pair)
                queue.append(pair)
    return True,len(seen)


class Logic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=Random(410)
        cls.prompts=[()]+[tuple(rng.choices(range(4),k=18)) for _ in range(256)]
        cls.raw,cls.bill=discover(cls.prompts,measure,4)

    def test_equivalence(self):
        self.assertEqual(whole(emit(self.raw).dump(),0),(True,64))
        self.assertEqual(len(json.loads(self.raw)['init']),6)
        self.assertEqual(max(len(u) for row in json.loads(self.raw)['update'] for u,t in row),4)

    def test_refits(self):
        new,log=rebase(self.raw)
        self.assertEqual((log[0]['before'],log[-1]['after']),(108,72))
        self.assertEqual(whole(emit(new).dump(),0),(True,64))
        rng=Random(85)
        for i in range(6):
            examples=[(w,truth(w)[i]) for w in (tuple(rng.choices(range(4),k=17)) for _ in range(32))]
            for k in (16,32):
                # Original failed transfer preserved, even though source is exact.
                self.assertEqual(whole(refit(self.raw,examples[:k]),i)[0],i!=5)
                self.assertEqual(whole(refit(new,examples[:k]),i),(True,64))

    def test_remove(self):
        g=json.loads(self.raw)
        found=False
        for row in g['update']:
            for rule in row:
                if len(rule[0])==4:
                    found=True
                    rule[0].pop()
                    rule[1]=rule[1][:8]
        self.assertTrue(found)
        self.assertFalse(whole(emit(json.dumps(g)).dump(),0)[0])
        self.assertTrue(whole(emit(self.raw).dump(),0)[0])

    def test_incomplete(self):
        self.assertIsNone(support([(0,1,1),(0,0,1)],(0,1,0),2))
        self.assertIsNone(discover(self.prompts,measure,4,cap=5)[0])
