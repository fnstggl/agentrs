"""Counterexample and small direct fixtures for conditional writer verification."""
import unittest
import numpy as np

if __package__:
    from . import verify_projection as a, verify_written as b
else:
    import verify_projection as a, verify_written as b


class TestProjection(unittest.TestCase):
    def test_exact_moment(self):
        clauses=[0]*660
        masks=[0]*4096
        truth=np.zeros(4096,dtype=int)
        for m,rule in [(1,[(0,1,2),(3,4,5),(6,7,8),(9,10,11)]),
                       (15,[(0,8,6),(5,7,4),(2,11,9),(1,3,10)])]:
            masks[sum(1<<c for x,y,c in rule)]+=m
            for t in rule:
                clauses[a.l.LOOKUP[t]]+=m
            truth+=m*np.array([1 if a.r.predicate(rule,x) else -1 for x in range(4096)])
        actual=a.project(16,clauses,masks)
        self.assertTrue(np.array_equal(actual,a.DESIGN.T@truth/65536))
        with self.assertRaisesRegex(ValueError,'normalization'):
            a.project(15,clauses,masks)

    def test_repeated_marginal(self):
        # Share gives E = first AND NOT second. Equal masks
        # force E=0, yet independent perturbation gives two signals.
        w=[[0,1,3],[1,1],[1,0,3],[1,0],[0]]
        self.assertEqual(a.l.firing_table(w)[3],[0,1,0,0])
        z=list(a.observe(3,0,w,0))
        self.assertEqual(z,[[3,-1,(2401/4096)**2],[3,1,(1695/4096)**2]])
        self.assertGreater(z[0][2],z[1][2])

    def test_integer_gate(self):
        v=[0]*79
        v[13+a.PAIRS.index((1,10))]=16
        word=[[0,1,0],[1,1],[0]]
        for edit in ('intact','cut','sham'):
            raw=b.build('Share',weights=v,edit=edit).dump().encode()
            bits,truth,*_=b.execute('Share',raw,v,edit,[word])
            self.assertEqual(bits,[int(edit!='cut')])
            self.assertEqual(truth.sum(),0 if edit=='cut' else 2048)
            if edit!='cut':
                with self.assertRaisesRegex(ValueError,'trigger'):
                    b.execute('Share',raw,[-x for x in v],edit,[word])


if __name__=='__main__':
    unittest.main()
