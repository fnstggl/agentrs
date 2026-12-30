"""Independent count identities, exact restrictions and replay tests."""
from hashlib import sha256
from itertools import combinations
import json
from math import comb
import unittest

if __package__:
    from .duo_inverse import bank,draw,solve,prepare
    from .duo_fixtures import fixture,score
else:
    from duo_inverse import bank,draw,solve,prepare
    from duo_fixtures import fixture,score


def equality(bit=1):
    return [[0]*5,[0]*5,bit]


def force(edge):
    # Design a comparison requiring the specified signed edge. These
    # fixtures use the target explicitly and do not constitute a buyer.
    i,j,d,s = edge
    a = [0]*5
    a[0] = 1<<i
    a[d] |= 1<<j
    b = [1<<i,0,1<<i,0,(1<<i) if s>0 else 0]
    return [a,b,int(s>0)]


def exact_counts(r,t):
    n = 28-r-t
    same = comb(n,6-r)*2**(6-r) if not t else 0
    late = (comb(n,3-r)*comb(n-3+r,3-t)*2**(3-r)*4**(3-t)
            if max(r,t)<=3 else 0)
    return same,late


def code(graph):
    return tuple(sorted(tuple(edge) for edge in graph))


class Comparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare()

    def test_counts(self):
        direct = [[0,7,0,-1],[2,5,0,1],[1,3,0,-1]]
        delayed = [[3,6,1,-1],[5,4,1,1],[7,6,1,-1]]
        for r,t in ((0,0),(1,0),(0,1),(1,2),(3,3)):
            seen = direct[:r]+delayed[:t]
            rows = [equality()]+list(map(force,seen))
            models,m = bank(rows,sample=128,design=16,shortcut=False)
            self.assertEqual((m['direct'],m['delayed']),exact_counts(r,t))
            self.assertEqual(len(models),len(set(map(code,models))))
            self.assertTrue(all(all(edge in g for edge in seen) for g in models))
            if r+t==6:
                self.assertEqual(list(map(code,models)),[code(seen)])

    def test_hidden_edge(self):
        for delay in (False,True):
            graph,tapes = fixture(9,delay)
            seen = graph[:5]
            rows = [equality()]+list(map(force,seen))+tapes[1:6]
            used = {frozenset((i,j)) for i,j,d,s in seen}
            dated = sum(edge[2] for edge in seen)
            expected = []
            for i,j in combinations(range(8),2):
                if frozenset((i,j)) in used:
                    continue
                for p,q,d in ((i,j,0),(i,j,1),(j,i,1)):
                    if d+dated not in (0,3):
                        continue
                    for s in (-1,1):
                        g = seen+[[p,q,d,s]]
                        if all((score(a,g)>=score(b,g))==y for a,b,y in rows):
                            expected.append(code(g))
            found,m = bank(rows,shortcut=False)
            self.assertEqual(sorted(expected),sorted(map(code,found)))
            self.assertEqual(m['direct']+m['delayed'],len(found))

    def test_incompatibility(self):
        rows = [equality(),force([0,3,0,-1]),force([3,0,1,-1])]
        self.assertEqual(bank(rows)[0],[])
        self.assertEqual(bank([equality(0),equality(1)])[0],[])
        for y in (0,1):
            chosen,m = solve([equality(y)])
            self.assertEqual((chosen,m['flip'],m['old']),([],1-y,1))

    def test_projection(self):
        _,rows = fixture(0,True)
        found,m = bank(rows,shortcut=False)
        self.assertTrue(found)
        for g in found:
            self.assertEqual(len(g),6)
            self.assertEqual(len({frozenset(e[:2]) for e in g}),6)
            self.assertIn(sum(e[2] for e in g),(0,3))
            self.assertTrue(all(score(a,g)>=score(b,g) if y else score(a,g)<score(b,g)
                                for a,b,y in rows))
        self.assertLessEqual(m['agreement'],m['vote_agreement'])
        self.assertEqual(m['digest'],sha256(json.dumps(found,separators=(',',':')).encode()).hexdigest())
        self.assertEqual(solve(rows,shortcut=False),(found[0],m))

    def test_draw(self):
        trial = [equality()]
        models,m = draw(trial)
        self.assertEqual(len(models),4096)
        self.assertLess(abs(m['kept_direct']-2048),160)
        self.assertEqual(m['kept_direct'],sum(all(e[2]==0 for e in g) for g in models))
        self.assertEqual(m['design_preds'],0)
        g,_ = fixture(0,False)
        trial += list(map(force,g[:5]))
        support,_ = bank(trial)
        draws,log = draw(trial,size=1024,seed=135)
        self.assertEqual(set(map(code,draws)),set(map(code,support)))
        self.assertEqual(len(set(map(code,draws))),46)
        self.assertEqual(draw(trial,size=1024,seed=135),(draws,log))
        self.assertNotEqual(draw(trial,size=1024,seed=136)[1]['digest'],log['digest'])
        self.assertEqual(draw([equality(0)],size=3)[0],[[],[],[]])
        with self.assertRaises(ValueError):
            draw(trial,seed=-1)

    def test_identifiability(self):
        seen = set()
        for i,j in combinations(range(8),2):
            for u,v,d in ((i,j,0),(i,j,1),(j,i,1)):
                for sign in (-1,1):
                    edge = [u,v,d,sign]
                    a,b,y = force(edge)
                    self.assertEqual(score(a,[edge])>=score(b,[edge]),bool(y))
                    self.assertNotEqual(score(a,[])>=score(b,[]),bool(y))
                    self.assertNotEqual(score(a,[[u,v,d,-sign]])>=score(b,[[u,v,d,-sign]]),bool(y))
                    self.assertEqual(score(a+[0]*5,[edge]),score(a,[edge]))
                    seen.add((tuple(a),tuple(b)))
        self.assertEqual(len(seen),168)

    def test_invalid(self):
        for obj in ([],[[]],[[[0]*5,[1]*5,1]],[[[0]*4,[0]*5,1]],
                    [equality(2)],[equality(False)],[equality(),[[256]*5,[0]*5,0]]):
            with self.assertRaises(ValueError):
                bank(obj)


if __name__=='__main__':
    unittest.main()
