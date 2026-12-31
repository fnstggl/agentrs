"""SQL versus a separate list evaluator on synthetic fixtures only."""
from collections import Counter
from itertools import product
from random import Random
import unittest

if __package__:
    from . import source as s
else:
    import source as s


def plain(expr, rows):
    if type(expr) is int:
        return [row[expr] for row in rows]
    a = plain(expr[1], rows)
    f = expr[0]
    if len(expr) == 3:
        op = dict(add=int.__add__, sub=int.__sub__, min=min, max=max)[f]
        return list(map(op, a, plain(expr[2], rows)))
    if f == 'lag':
        return [0]+a[:-1]
    if f == 'delta':
        return [v-(a[t-1] if t else 0) for t, v in enumerate(a)]
    agg = dict(sum3=sum, min3=min, max3=max)[f]
    return [agg(a[max(t-2,0):t+1]) for t in range(len(a))]


def strip(t, tags, path=()):
    if type(t) is int:
        return t
    if len(t)==2:
        tags.append((path,t[0]))
        return strip(t[1],tags,path)
    return [t[0],strip(t[1],tags,path+(0,)),strip(t[2],tags,path+(1,))]


class Source(unittest.TestCase):
    def test_present_rows_and_reset(self):
        a = [[i, 0, 0, 0, 0, 0] for i in [-2,-3,2,1]]
        b = [[i, 0, 0, 0, 0, 0] for i in [2,3,-2,-1]]
        self.assertEqual(s.labels((['sum3',0],1),[a,b]),[[-2,-5,-3,0],[2,5,3,0]])
        self.assertEqual(s.labels((['min3',0],1),[b]),[[2,2,-2,-2]])
        self.assertEqual(s.labels((['max3',0],1),[a]),[[-2,-2,2,2]])
        self.assertEqual(s.labels((['lag',0],1),[a,b]),[[0,-2,-3,2],[0,2,3,-2]])
        self.assertEqual(s.labels((['delta',0],-1),[a,b]),[[2,1,-5,1],[-2,-1,5,-1]])

    def test_nesting(self):
        r = Random(9205613)
        for width in (1, 8, 13):
            lots = [[[r.randint(-3,3) for _ in range(6)] for _ in range(width)] for _ in range(3)]
            for a,b in product(s.UNARY, repeat=2):
                for op in s.BINARY:
                    for t in ([a,[op,0,[b,1]]],[op,[a,2],[b,2]]):
                        expected = [[-v for v in plain(t,lot)] for lot in lots]
                        self.assertEqual(s.labels((t,-1),lots),expected)

    def test_generated(self):
        for g in range(44276,44308):
            systems = s.systems(g)
            self.assertEqual(systems,s.systems(g))
            self.assertEqual(tuple(systems),s.KINDS)
            self.assertEqual((systems['keep'],systems['invert']),((0,1),(0,-1)))
            self.assertTrue(1<=systems['reroute'][0]<6)
            self.assertEqual(len({systems[k][-1] for k in s.KINDS[2:]}),1)
            tags, nested = [], []
            tree = strip(systems['branch'][0],tags)
            self.assertEqual(strip(systems['path'][0],nested),tree)
            self.assertEqual(len(tags),2)
            self.assertEqual([k for _,k in tags],[k for _,k in nested])
            p,q = [slot for slot,_ in tags]
            self.assertNotEqual(p,q[:len(p)])
            p,q = [slot for slot,_ in nested]
            self.assertTrue(len(p)<len(q) and q[:len(p)]==p)
            def leaves(t):
                return [t] if type(t) is int else leaves(t[1])+leaves(t[2])
            c = Counter(leaves(tree))
            self.assertEqual(set(c),set(range(6)))
            self.assertEqual(sorted(c.values()),[1,1,1,1,1,2])
            trials = s.goals(g)[:4]
            for expr,sign in systems.values():
                self.assertEqual(s.labels((expr,sign),trials),
                                 [[sign*v for v in plain(expr,z)] for z in trials])

    def test_contract(self):
        lots = s.goals(86429)
        self.assertEqual(len(lots),128)
        self.assertTrue(all(len(z)==13 for z in lots))
        r = Random(8361710+86429)
        self.assertEqual(lots,[[[r.randrange(-3,4) for _ in range(6)] for _ in range(13)] for _ in range(128)])
        self.assertEqual(s.initial(0),[[0]*6]*8)
        self.assertEqual(s.initial(1),[[3]*6]+[[0]*6]*7)
        ask = s.port((['sum3',3],-1))
        with self.assertRaises(ValueError):
            ask(s.initial(1))
        self.assertEqual(ask(s.initial(0)),[0]*8)
        self.assertEqual(ask(s.initial(1)),[-3,-3,-3]+[0]*5)
        with self.assertRaises(ValueError):
            ask(lots[0])
        for _ in range(30):
            self.assertEqual(ask([[1]*6]*8),[-1,-2]+[-3]*6)
        with self.assertRaises(ValueError):
            ask(s.initial(0))

    def test_rejection(self):
        lot = s.initial(0)
        for bad in [6,-1,True,['lag'],['sum3',0,1],['add',1],['bad',1],['lag','c0']]:
            with self.assertRaises(ValueError):
                s.labels((bad,1),[lot])
        cycle=['lag']
        cycle.append(cycle)
        with self.assertRaises(ValueError):
            s.port((cycle,1))
        with self.assertRaises(ValueError):
            s.port((0,True))
        for bad in [[],[[]],[lot,lot[:4]],[[[True]*6]],[[[4]*6]],[[[1,2]]],[lot+lot]]:
            with self.assertRaises(ValueError):
                s.labels((0,1),bad)


if __name__=='__main__':
    unittest.main()
