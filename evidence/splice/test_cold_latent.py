"""Independent labelled enumeration and consistency tests for the hidden readout."""
from itertools import product
import json
from random import Random
import unittest

if __package__:
    from . import cold_latent
else:
    import cold_latent


def direct(n, k, rows, queries):
    """Enumerate every named table and every decoder, with no symmetry reduction."""
    count = 0
    hist = [[0,0] for _ in queries]
    for raw in product(range(n), repeat=n*k):
        table = [raw[i:i+k] for i in range(0,n*k,k)]

        def terminal(word):
            state = 0
            for a in word:
                state = table[state][a]
            return state

        labels = [(terminal(q),v) for q,v in rows]
        atoms = list(map(terminal,queries))
        for bits in product((0,1),repeat=n):
            if all(bits[s]==v for s,v in labels):
                count += 1
                for bins,state in zip(hist,atoms,strict=True):
                    bins[bits[state]] += 1
    return count,hist


class Hidden(unittest.TestCase):
    def check(self,n,k,rows,queries):
        out = cold_latent.solve(n,k,rows,queries)
        self.assertTrue(out["complete"])
        self.assertEqual(out,json.loads(json.dumps(out,allow_nan=False)))
        self.assertEqual((out["count"],out["forecasts"]),direct(n,k,rows,queries))
        if out["count"]:
            table,decoder = out["witness"]
            self.assertEqual((len(table),len(decoder)),(n*k,n))
            for word,y in rows:
                result = 0
                for event in word:
                    result = table[k*result+event]
                self.assertEqual(decoder[result],y)
        else:
            self.assertIsNone(out["witness"])
        s = out["stats"]
        self.assertEqual(s["visits"],s["observation_nodes"]+s["forecast_nodes"])
        self.assertEqual(s["observation_nodes"],s["splits"]+s["rejected"]+s["leaves"])
        self.assertLessEqual(s["peak_states"],n)
        self.assertLessEqual(s["peak_assigned"],n*k)
        return out

    def test_binary_pairs(self):
        words = [list(q) for t in range(1,5) for q in product(range(2),repeat=t)]
        constraints = list(product(words[:6],[0,1]))
        for a,b in product(constraints,repeat=2):
            self.check(2,2,[a,b],words)

    def test_full_three_by_three(self):
        queries = [[0,0,1],[1],[2,1,1],[2,1,1,2,0],[2,1,1],[2,2,0,2],
                   [0,2,1]*10+[0,2],[2,1,2],[1,0],[2,0,1,0],[0,0,0]]
        cases = [[([0],1)],
                 [([0,2,1],1),([1,1],0),([1,1,2],1),([2,0,1],0)],
                 [([0],0),([1],0),([2],0),([2,0],0),([1,1],0)]]
        for rows in cases:
            out = self.check(3,3,rows,queries)
            self.assertGreater(out["stats"]["symmetry_skipped"],0)
        out = self.check(3,3,[([0],0)],[[1,2],[1,0,2],[1,0,0],[1,1,0]])
        self.assertGreater(out["stats"]["shared_extensions"],0)

    def test_long_recurrence_and_unobserved_decoders(self):
        queries = [[0]*k for k in (1,2,3,4,7,8,31,32)]
        self.check(5,1,[([0]*2,1),([0]*7,0)],queries)
        out = self.check(2,1,[([0],0),([0,0],0)],queries)
        self.assertEqual(out["count"],7)
        self.assertEqual(out["forecasts"],[[7,0]]*len(queries))
        out = self.check(2,1,[([0],0),([0,0],0),([0,0,0],1)],queries)
        self.assertEqual(out["count"],0)
        self.assertEqual(out["forecasts"],[[0,0]]*len(queries))

    def test_marginal_as_conditioned_count(self):
        n,k = 4,3
        rows = [([0],1),([0,1],0),([1,2],1),([1,0,1],1),([2,2],0),
                ([1,2,0],0),([0,0,2,0],1),([0,0],1),([2,0,0,1],1)]
        queries = [[0,1,1],[1,0],[0,2,2],[1,2,1,1],[0,1,1],[2,2]]
        base = cold_latent.solve(n,k,rows,queries)
        self.assertTrue(base["complete"])
        self.assertGreater(base["count"],0)
        for q,hist in zip(queries,base["forecasts"],strict=True):
            for y in range(2):
                extra = cold_latent.solve(n,k,[*rows,(q,y)],[])
                self.assertTrue(extra["complete"])
                self.assertEqual(extra["count"],hist[y])

    def test_exact_wide_prior(self):
        n,k = 6,40
        total = 2**n*n**(n*k)
        queries = [[0],[1],[0,0],[1]]
        prior = cold_latent.solve(n,k,[],queries)
        self.assertEqual(prior["count"],total)
        self.assertEqual(prior["forecasts"],[[total//2]*2]*len(queries))
        base = cold_latent.solve(n,k,[([0],1)],queries)
        z = total//2
        self.assertEqual(base["count"],z)
        # The two single-symbol terminals coincide with probability 1/n.
        # Repeating symbol zero instead gives (2n-1)/n² because a reset
        # self-loop repeats the initial visit to the same cell.
        y = z*(n+1)//(2*n)
        repeat = z*(n*n+2*n-1)//(2*n*n)
        self.assertEqual(base["forecasts"],[[0,z],[z-y,y],[z-repeat,repeat],[z-y,y]])
        both = cold_latent.solve(n,k,[([0],0),([1],1)],[[2]])
        expected = total*(n-1)//(4*n)
        self.assertEqual(both["count"],expected)
        self.assertEqual(both["forecasts"],[[expected//2]*2])

    def test_duplicate_flip_and_replay(self):
        rng = Random("hidden-replay")
        rows = [([0],0),([1,2],1),([1,0,1],0)]
        qs = [[rng.randrange(3) for _ in range(rng.randint(1,9))] for i in range(15)]
        a = cold_latent.solve(3,3,rows,qs)
        b = cold_latent.solve(3,3,rows[::-1]+rows,qs[::-1])
        self.assertEqual(a["count"],b["count"])
        self.assertEqual(a["witness"],b["witness"])
        self.assertEqual(a["forecasts"],b["forecasts"][::-1])
        c = cold_latent.solve(3,3,[(w,1-y) for w,y in rows],qs)
        self.assertEqual(a["count"],c["count"])
        self.assertEqual(a["forecasts"],[v[::-1] for v in c["forecasts"]])
        cold_latent.solve(3,3,[*rows,(qs[0],1)],qs[1:])
        self.assertEqual(a,cold_latent.solve(3,3,rows,qs))

    def test_budget(self):
        args = (3,3,[([0],0)],[[1,0,2],[1,0],[1,1,0]])
        full = cold_latent.solve(*args)
        cap = full["stats"]["visits"]
        for limit in (0,1,cap-1):
            miss = cold_latent.solve(*args,limit=limit)
            self.assertFalse(miss["complete"])
            self.assertIsNone(miss["count"])
            self.assertIsNone(miss["forecasts"])
            self.assertEqual(miss["stats"]["visits"],limit)
        self.assertIsNotNone(miss["witness"])
        self.assertTrue(cold_latent.solve(*args,limit=cap)["complete"])

    def test_invalid(self):
        for args in ((1,2,[],[]),(7,2,[],[]),(6,43,[],[]),(3,0,[],[]),
                     (3,3,[([0],2)],[]),(3,3,[([0],True)],[]),(3,3,[([],1)],[]),
                     (3,3,[([0],)],[]),(3,3,[],[[-1]]),(3,3,[],[[3]]),
                     (3,3,[],[[1.]]),(3,3,[],[[False]]),(3,3,[],[[0]*33]),
                     (3,3,[],[[]]),(3,3,[],[],False),(3,3,[],[],-1)):
            with self.assertRaises(ValueError):
                cold_latent.solve(*args)


if __name__ == "__main__":
    unittest.main()
