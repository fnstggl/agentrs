"""Independent comparison of SAT constraints and explicit bit operations."""
from itertools import product
import json
import unittest

from pysat.solvers import Minisat22

if __package__:
    from . import shuttle_sat as sat
    from .shuttle_sat_smoke import sample, direct
else:
    import shuttle_sat as sat
    from shuttle_sat_smoke import sample, direct


class TestShuttleSat(unittest.TestCase):
    def test_fixed_assignments(self):
        # Check SAT iff replay agrees for 496 fixed mechanisms per fixture.
        ident = tuple(range(8))
        perms = list(product(*[(ident, ident[x+1:]+ident[:x+1]) for x in range(3)]))
        for witness in [('memory',perms[7],0,1,0), ('load',perms[3],1,3,1)]:
            contexts = [(8,(1,0,2,1)), (201,(0,1,1,2)), (3,(0,2,1,0))]
            data = [(m,w,direct(witness,m,w)) for m,w in contexts]
            prob = sat._Problem(sat._normalize(data)[0])
            ok = 0
            with Minisat22(bootstrap_with=prob.cnf) as cnf:
                for index, (kind, special, t) in enumerate(sat.MODES):
                    for flip, p in product((0,1), perms):
                        spec = kind,p,special,t,flip
                        assume = [prob.mode[index],prob.flip if flip else -prob.flip]
                        assume += [prob.p[x][i][j] for x, row in enumerate(p) for i,j in enumerate(row)]
                        cnf.conf_budget(20000)
                        result = cnf.solve_limited(assumptions=assume)
                        self.assertIs(result, all(direct(spec,m,w) == r for m,w,r in data))
                        ok += int(result)
            self.assertTrue(0 < ok < 496)

    def test_ambiguity_and_modes(self):
        rows = [(0,(1,0,2,2),(1,1,1,1))]
        models, s = sat.solve(rows, count=32)
        self.assertEqual(len(set(models)),32)
        self.assertEqual({(k,x,y) for k,p,x,y,flip in models}, set(sat.MODES))
        self.assertTrue(all(z[-1] == 1 for z in models))
        self.assertEqual(s['stop'], 'count')
        self.assertFalse(s['complete'] or s['unique'])
        json.dumps(s)

    def test_exhaustion_and_repeat(self):
        for key,kind in [(0,'plain'), (5,'memory'), (2,'load')]:
            truth, rows = sample(key,kind)
            result = sat.solve(rows)
            self.assertEqual(result, sat.solve(rows[::-1]))
            self.assertTrue(result[1]['unique'])
            self.assertEqual(result[0], [truth])
            self.assertLessEqual(result[1]['conflicts'], result[1]['budget'])

    def test_conflict_stop(self):
        _, rows = sample(2, 'memory')
        models, s = sat.solve(rows[:16],budget=1)
        self.assertEqual(models, [])
        self.assertEqual(s['stop'],'budget')
        self.assertFalse(s['complete'] or s['unique'])
        models, s = sat.solve(rows[:16],budget=s['guard']+1)
        self.assertEqual(s['stop'],'budget')
        self.assertTrue(0 < s['conflicts'] <= s['budget'])

    def test_impossible(self):
        for rows in ([(255,(1,0,2,1),(0,1,0,1))],
                     [(2,(0,0,0,1),(1,0,1,0)), (2,(0,0,1,1),(1,1,1,0))]):
            models, s = sat.solve(rows)
            self.assertEqual(models, [])
            self.assertTrue(s['complete'])
            self.assertFalse(s['unique'])

    def test_validation(self):
        for row in [(256,(0,)*4,(0,)*4), (0,(0,)*4,(2,)*4), (3,(0,3,0,1),(0,)*4),
                    (0,(0,)*3,(1,)*3), (0,(0,)*4,(True,)*4)]:
            with self.assertRaises(ValueError):
                sat.solve([row])


if __name__ == '__main__':
    unittest.main()
