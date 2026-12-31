"""Small challenges for the downstream capture reader."""
import unittest
import numpy as np
if __package__:
    from . import screen_check as q
else:
    import screen_check as q


class Checks(unittest.TestCase):
    def test_posterior(self):
        z = np.array([[1,1,0],[0,1,1],[1,0,1]])
        # Marginal unanimous answer 1,1,1 has no corresponding program.
        values = q.utility(z,[4,5,6])
        self.assertEqual(values['ceiling'],30)
        self.assertEqual(values['utility'],[23,25,27])
        self.assertEqual(values['best'],2)
        self.assertEqual(values['denominator'],45)
        self.assertEqual(q.utility(z,[1,1,1])['best'],0)
        with self.assertRaises(ValueError):
            q.utility(z,[1,0,1])

    def test_menu(self):
        bank = dict(survivors=[0,0,1],signs=[1,1,-1],costs=[0,0,1])
        chosen,summary = q.block(831,8,bank)
        self.assertTrue(summary['fallback'])
        self.assertEqual(summary['weights'],[.5,.5,0.])
        self.assertEqual(summary['selected'],list(range(4)))
        self.assertEqual(len(chosen),4)
        _,reweighted = q.block(831,8,dict(bank,weights=[1,2,1]))
        self.assertFalse(reweighted['fallback'])
        self.assertEqual(sorted(z[1] for z in reweighted['ordered'][0]['answers']),[.25,.75])

    def test_small_grammar(self):
        x = q.v.draw(38104,8*6).reshape(6,8,6)
        values = q.fixed_matrix(x)
        self.assertEqual(values.shape,(2598,6,8))
        for i in (0,5,6,125,1301,1302,1348,2597):
            np.testing.assert_array_equal(values[i],q.row_predictions(q.fixed_tree(i),x))
        best,info = q.fixed(values,-x[...,5])
        self.assertEqual(info['indices'],[0,5,5])
        self.assertEqual(best['fixed'],5)
        with self.assertRaises(ValueError):
            q.row_predictions([[0,-1,1,0],[1,0,2,1]],x)


if __name__=='__main__':
    unittest.main()
