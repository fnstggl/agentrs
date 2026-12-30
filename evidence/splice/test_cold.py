"""Independent exhaustive checks for demand-driven terminal inference."""
from itertools import product
import json
from random import Random
import unittest

if __package__:
    from . import cold
else:
    import cold


def read(values, width, memory, word):
    if not memory:
        return values[word[-1]]
    grid = iter(values)
    table = list(zip(*[grid]*width, strict=True))
    out = 0
    for event in word:
        out = table[out][event]
    return out


def brute(s, k, rows, queries, memory):
    hist = [[0]*s for q in queries]
    accepted = []
    for table in product(range(s),repeat=k*(s if memory else 1)):
        if any(read(table,k,memory,word) != y for word,y in rows):
            continue
        accepted.append(table)
        for count, word in zip(hist,queries,strict=True):
            count[read(table,k,memory,word)] += 1
    return accepted,hist


class TestCold(unittest.TestCase):
    def compare(self, n, k, rows, queries, memory=True):
        valid, expected = brute(n,k,rows,queries,memory)
        out = cold.solve(n,k,rows,queries,memory)
        self.assertEqual(out, json.loads(json.dumps(out,allow_nan=False)))
        self.assertTrue(out["complete"])
        self.assertEqual(out["count"],len(valid))
        self.assertEqual(out["forecasts"],expected)
        if valid:
            self.assertIn(tuple(out["witness"]),valid)
        else:
            self.assertIsNone(out["witness"])
        work = out["stats"]
        self.assertEqual(work["visits"],work["observation_nodes"]+work["forecast_nodes"])
        self.assertLessEqual(work["peak_assigned"],work["cells"])
        self.assertEqual(work["leaves"]+work["rejected"]+work["splits"],work["observation_nodes"])
        return out

    def test_all_short_pairs(self):
        for memory in [False,True]:
            tests = [list(q) for d in range(1,4) for q in product(range(2),repeat=d)]
            examples = list(product(tests[:6],range(2)))
            for a,b in product(examples,repeat=2):
                self.compare(2,2,[a,b],tests,memory)

    def test_prefix_order_and_fresh_replay(self):
        rng = Random("separate-cold-enumeration")
        for n,k in ((1,3),(2,3),(3,2),(3,3)):
            for memory in [True,False]:
                op = [rng.randrange(n) for _ in range((n if memory else 1)*k)]
                words = [[rng.randrange(k) for _ in range(rng.randint(1,10))] for _ in range(28)]
                rows = [(q,read(op,k,memory,q)) for q in words[:12]]
                tests = [*words[12:],words[0],words[-1]]
                for m in (0,2,7,12):
                    prefix = rows[:m]
                    original = self.compare(n,k,prefix,tests,memory)
                    alternate = prefix[::-1]+prefix
                    copy = cold.solve(n,k,alternate,tests[::-1],memory)
                    self.assertEqual(original["count"],copy["count"])
                    self.assertEqual(original["witness"],copy["witness"])
                    self.assertEqual(original["forecasts"],copy["forecasts"][::-1])
                    bad = [*prefix, (words[0],(rows[0][1]+1)%n)]
                    cold.solve(n,k,bad,[],memory)
                    self.assertEqual(original,cold.solve(n,k,prefix,tests,memory))

    def test_recurrent_and_incompatible_marginals(self):
        q = [[0],[0,0],[0,0,0]]
        out = self.compare(2,1,[([0,0],1)],q)
        self.assertEqual(out["witness"],[1,1])
        self.assertEqual(out["count"],1)
        self.assertEqual(out["stats"]["splits"],0)
        out = self.compare(2,1,[([0,0],0)],q)
        self.assertEqual(out["count"],3)
        # Both marginal cells can be one, but assigning both ones contradicts the reply.
        feasible,_ = brute(2,1,[([0,0],0)],[],True)
        self.assertEqual([set(col) for col in zip(*feasible)],[{0,1},{0,1}])
        self.assertNotIn((1,1),feasible)
        self.assertEqual(out["forecasts"],[[2,1],[3,0],[2,1]])

    def test_reachable_equivalence_and_unreachable_mass(self):
        q = [[1],[0,0,0],[1,1,1,0,1,0,0,1]]
        out = self.compare(3,2,[([0],0),([1],0)],q)
        self.assertEqual(out["count"],3**4)
        self.assertEqual(out["forecasts"],[[81,0,0]]*3)
        self.assertEqual(out["stats"]["leaves"],1)
        self.assertEqual(out["stats"]["peak_assigned"],2)

    def test_memoryless_contradiction(self):
        rows = [([1,0],1),([0],0)]
        q = [[1,0],[1],[0,1,1]]
        out = self.compare(2,2,rows,q,False)
        self.assertEqual(out["count"],0)
        self.assertEqual(out["forecasts"],[[0,0]]*3)
        self.assertGreater(self.compare(2,2,rows,q)["count"],0)
        out = self.compare(3,2,[([0,1],0),([0,1],1)],q)
        self.assertGreater(out["stats"]["tail_conflicts"],0)

    def test_wide_counts(self):
        for n,k in ((5,11),(32,8)):
            rows = [([1],1)]
            out = cold.solve(n,k,rows,[[1],[0],[0,0]])
            self.assertTrue(out["complete"])
            z = n**(n*k-1)
            self.assertGreater(z,2**64)
            self.assertEqual(out["count"],z)
            self.assertEqual(out["forecasts"][0],[0,z]+[0]*(n-2))
            self.assertEqual(out["forecasts"][1],[z//n]*n)
            self.assertEqual(out["forecasts"][2],
                             [z*(2*n-1)//(n*n)]+[z*(n-1)//(n*n)]*(n-1))
        out = cold.solve(32,256,[],[[255],[0,255]],False)
        self.assertEqual(out["count"],32**256)
        self.assertEqual(out["forecasts"],[[32**255]*32]*2)

    def test_exhaustion(self):
        rows,queries = [([0,1],1)], [[1,1],[0,0,1]]
        base = self.compare(3,2,rows,queries)
        n = base["stats"]["visits"]
        for cap in [0,1,n-1]:
            limited = cold.solve(3,2,rows,queries,limit=cap)
            self.assertFalse(limited["complete"])
            self.assertIsNone(limited["count"])
            self.assertIsNone(limited["forecasts"])
            self.assertEqual(limited["stats"]["visits"],cap)
            self.assertEqual(limited["stats"]["capped"],True)
        self.assertIsNotNone(limited["witness"])
        self.assertEqual(read(limited["witness"],2,True,rows[0][0]),1)
        full = cold.solve(3,2,rows,queries,limit=n)
        self.assertTrue(full["complete"])
        self.assertEqual(full["count"],base["count"])
        self.assertEqual(full["forecasts"],base["forecasts"])

    def test_invalid(self):
        for args in ((0,1,[],[]),(True,1,[],[]),(4,65,[],[]),(1,257,[],[]),
                     (2,2,[([],0)],[]),(2,2,[([0],True)],[]),(2,2,[([0],-1)],[]),
                     (2,2,[([0],2)],[]),(2,2,[([1,0],)],[]),(2,2,[],[[2]]),
                     (2,2,[],[[.1]]),(2,2,[],[[False]]),(2,2,[],[[]]),
                     (2,2,[],[[0]*257]),(2,2,[],[],1),(2,2,[],[],True,-1)):
            with self.assertRaises(ValueError):
                cold.solve(*args)


if __name__ == "__main__":
    unittest.main()
