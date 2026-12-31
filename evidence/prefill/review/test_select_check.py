"""Synthetic selective-write probes, decision boundaries and D01 interventions."""
import unittest
import numpy as np
from prefill.review import fields as f
if __package__:
    from . import sparse_model_check as a, select_check as s
else:
    import sparse_model_check as a
    import select_check as s


class TestSelective(unittest.TestCase):
    def test_sign_boundaries(self):
        edge = np.zeros((21,21))
        law = np.zeros(21)
        edge[2,7],edge[5,7],edge[0,6] = 1,2,-1
        law[3],law[7] = -1,1
        model = a.classify(edge,law)
        self.assertEqual(a.relation(model),{(2,7),(5,7)})
        self.assertEqual(model[1], [int(i==7) for i in range(21)])
        self.assertEqual(model[2][7],36)
        for invalid in ([1,*model[1:]], [0,law.tolist(),model[2]],
                        [0,model[1],[1<<21]*21]):
            with self.assertRaises(ValueError):
                a.relation(invalid)

    def test_explanations(self):
        # Default on key two is added to a fresh zero.
        x = f.START+[[0,9,9,0,156]]
        v,edges = a.forced(x,[1,1,4])
        self.assertEqual(v,[False,True])
        self.assertEqual(edges,{(0,2)})
        model,r = a.fixed_map(x,[1,1,4],v,edges)
        self.assertEqual(model[1],[1]*21)
        self.assertEqual(r['losses'],[[10**6]*21,[0]*21])
        # An explicit one is indistinguishable from empty under a mean default.
        x = f.START+[[0,8,0,159]]
        v,edges = a.forced(x,[1,1,0])
        self.assertEqual(edges,set())
        self.assertEqual(v,[True,True])
        self.assertEqual(a.fixed_map(x,[1,1,0],v,edges)[0][1],[0]*21)

    def test_old_graph_and_edits(self):
        x = f.fresh(159435)[:16]+[[0,10,6,154,0,156],[0,8,8,7,6,154]]
        for expected,sign in f.source(159435).values():
            if expected[0]=='flat':
                model = [expected[1],[0]*21,[0]*21]
            else:
                mode,mask = a.prior_masks(expected)
                model = [0,[mode]*21,mask]
            _,raw,trace,cost = s.freeze(model,x)
            self.assertEqual(f.simulate(expected,x),trace)
            modified = s.edits(raw,trace,model[0],x)
            self.assertEqual(modified[2][0],raw)
            self.assertEqual(modified[0][2]-cost,21*(expected[0]!='flat'))

    def test_extreme(self):
        # All 21 laws total and all masks different.
        model = [0,[1]*21,[(1<<21)-1-(1<<i) for i in range(21)]]
        words = [[2,10,12,0,154+j] for j in range(21)]
        graph,raw,trace,_ = s.freeze(model,words)
        self.assertEqual(graph['cells'],22)
        self.assertLessEqual(graph['nodes']+21,256)
        self.assertEqual(s.edits(raw,trace,0,words)[1][1],trace)

    def test_independent_kernel(self):
        for floor in (0,1):
            for total in (0,1):
                self.assertAlmostEqual(a.kernel(total,total,6,6,6,floor),1)
            # Last of all keys is uniform. The other field stays empty.
            self.assertAlmostEqual(a.kernel(0,0,21,0,0,floor),(1+floor)/7)
            self.assertAlmostEqual(a.kernel(1,0,4,7,2,floor),a.kernel(0,1,7,4,2,floor))

    def test_reporting_first(self):
        y = [1,1]+[5]*30
        graph = dict(model=[0,[0]*21,[0]*21],sha='synthetic')
        z = s.score(graph,[1]*160,32,y,[5]*128,f.INSTALLED,False)
        self.assertTrue(z['flag'])
        self.assertEqual(z['hits'],128)
        self.assertEqual(z['first'],3)


if __name__=='__main__':
    unittest.main()
