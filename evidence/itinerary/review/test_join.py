"""Synthetic exact counts, saturation counterexamples and precondition checks."""
from itertools import combinations, permutations, product
from math import comb
import unittest

if __package__:
    from . import join, join_examples as cases
else:
    import join, join_examples as cases


def counts():
    word = [1,0]*7+[0]*4
    x,_,_ = cases.specimen(85462,0,word)
    for j in range(6):
        for index,p in enumerate(([1,2,3,0],[1,2,0,3])):
            b=x[3+2*j+index][1]
            b[1:]=join.I
            b[1+4*j:5+4*j]=p
    x[15][1][1:]=join.I
    return x, cases.read(0,word,x,3)


class TestJoin(unittest.TestCase):
    def test_complete_counts_and_residual_filter(self):
        # Each letter's multiplicity is recovered mod 3 and mod 4.
        # Least residues 11,7,0,0,0,0 sum to 18, so there is no carry.
        x,y=counts()
        spec,work=join.solve(x[:16],y[:16])
        self.assertEqual(cases.read(*spec,x[:16],3),y[:16])
        self.assertTrue(work['complete'])
        self.assertEqual(work['count'],comb(18,7))
        self.assertEqual(work['long_count'],work['bridges'])
        self.assertFalse(work['full_bank'])
        self.assertEqual(work['saved_long'],work['storage_limit'])
        actual = []
        for pos in combinations(range(18),7):
            z=[int(i in pos) for i in range(18)]
            def matches(page,pair):
                return all((cases.run(page,r,z)+3)%4==goal for r,goal in enumerate(pair))
            if all(matches(p,v) for (_,p),v in zip(x[16:],y[16:],strict=True)):
                actual.append(z)
        spec,work=join.solve(x,y)
        self.assertTrue(work['complete'] and work['full_bank'])
        self.assertEqual(work['bridges'],comb(18,7))
        self.assertEqual(work['candidates'], sorted(actual))
        self.assertEqual(cases.read(*spec,x,3),y)

    def test_functions_and_permutations(self):
        # A transient of length up to three followed by a cycle of length 1..4.
        for f in product(range(4),repeat=4):
            for root in range(4):
                self.assertEqual(cases.run([0,*f],root,[0]*3),
                                 cases.run([0,*f],root,[0]*15))
        a,b=[0]*12+[1]*6,[1]*6+[0]*12
        for f,g in product(permutations(range(4)),repeat=2):
            page = [0,*f,*g]+join.I[8:]
            for r in range(4):
                self.assertEqual(cases.run(page,r,a),cases.run(page,r,b))
        page=[0]+[0]*4+[1]*4+join.I[8:]
        self.assertEqual([cases.run(page,0,z) for z in [a,b]],[1,0])

    def test_disjoint_fixture(self):
        x,y,truth=cases.specimen(8116,1)
        spec,work=join.solve(x[:16],y[:16])
        self.assertEqual(spec[0],1)
        self.assertTrue(work['complete'] and work['full_bank'])
        self.assertIn(truth[1],work['candidates'])
        self.assertEqual(work['count'],2)
        z=work['witness']
        self.assertEqual([cases.run(z['page'],z['page'][0],z[key]) for key in ('a','b')],
                         z['destinations'])
        self.assertNotEqual(*z['destinations'])

    def test_invalid_schedule(self):
        x,y,_=cases.specimen(8121,0)
        with self.assertRaises(ValueError):
            join.solve(x[1:],y[1:])
        x[9][1][1]=x[9][1][2]
        with self.assertRaises(ValueError):
            join.solve(x,y)
        x,y,_=cases.specimen(8121,0)
        y[0][0]=True
        with self.assertRaises(ValueError):
            join.solve(x,y)

    def test_overflow_is_unknown(self):
        x,_,_=cases.specimen(85461,0,[])
        for _,p in x[3:]:
            p[1:]=join.I
        y=cases.read(0,[],x,0)
        spec,work=join.solve(x[:16],y[:16])
        self.assertEqual(spec,[0,[]])
        self.assertFalse(work['complete'] or work['full_bank'])
        self.assertIsNone(work['count'])
        self.assertEqual(work['bridges'],work['bridge_limit'])


if __name__=='__main__':
    unittest.main()
