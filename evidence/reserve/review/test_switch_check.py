"""Independent tests of simultaneous rebindings."""
from itertools import combinations
import unittest

import numpy as np
if __package__:
    from . import switch_check as audit
else:
    import switch_check as audit

o,h=audit.oracle,audit.h


def model(row):
    return h.model('fill',[h.PAIRS[o.JOBS[int(u)]] for u in row])


class Checks(unittest.TestCase):
    def test_rename_orbits(self):
        # Both roles for each third endpoint and a mixture of untouched edges.
        pairs=list(h.PAIRS[:24])
        start=h.model('fill',pairs)
        jobs=np.array(h.masks(start)[1:],np.int32)
        values,edits=o.orientations(jobs,0)
        self.assertEqual(len(values),128)
        self.assertTrue(np.all(edits%2==0))
        self.assertTrue(np.array_equal(edits,np.count_nonzero(values!=jobs,axis=1)))
        expected=set()
        for count in range(8):
            for flips in combinations(range(3,10),count):
                group=[]
                for i,j in pairs:
                    if i<2 and j in flips:
                        i=1-i
                    group.append((i,j))
                expected.add(tuple(group))
        self.assertEqual(expected,{model(row)[1] for row in values})
        for row in values[::7]:
            g=model(row)
            inverse=[tuple(sorted([v^1 if v<=1 else v for v in p])) for p in g[1]]
            self.assertIsNone(h.witness(g,h.model('fill',inverse)))

    def test_rank_and_sharing(self):
        rng=np.random.default_rng(935044)
        jobs=rng.choice(o.EDGES,size=24,replace=False)
        trials,_=o.orientations(jobs,10)
        table=rng.normal(size=(24,24))
        table=table+table.T
        self.assertTrue(np.allclose(o.values(trials,table),
             [12*o.bank.affinity(model(v),table) for v in trials]))
        words=h.OPEN+rng.integers(0,25,size=(14,14)).tolist()
        for k in [1,2]:
            options=[(o.bank.KINDS[k],model(q)[1]) for q in trials]
            response=[list(h.play(w,options[0])) for w in words]
            paid=o.paid(np.asarray(words,np.int32),np.asarray(response,np.int32),k,trials)
            data=o.search.observations(words,response)
            self.assertEqual(list(paid[:,0]),[o.search.objective(m,data) for m in options])

    def test_empty_or_single_group(self):
        unused=[j for j,(a,b) in enumerate(h.PAIRS) if min(a,b)>1]
        self.assertIsNone(o.orientations(o.EDGES[unused[:24]],0))
        self.assertIsNone(o.orientations(o.EDGES[[1]+unused[:23]],0))

    def test_price_corruption(self):
        initial=dict(cost=dict(cpu=.25,wall=.5,kib=45000))
        repair=dict(cpu=.5,wall=1.,kib=50000)
        emission=dict(cpu=.125,wall=.25,kib=42000)
        arms=dict(parent_cost=initial['cost'],repair=repair,emission=emission,
                  fit=dict(cpu=.75,wall=1.5,kib=50000),cost=dict(cpu=.875,wall=1.75,kib=50000))
        audit.prices(arms,initial)
        arms['fit']['cpu']-=.25
        with self.assertRaises(ValueError):
            audit.prices(arms,initial)


if __name__=='__main__':
    unittest.main()
