"""Local editor defects, equivalence and boundary cases."""
from collections import Counter
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import editor_review as r
else:
    import editor_review as r

app=r.app


class Edits(unittest.TestCase):
    def test_invalid_d03(self):
        obj=r.special()[0][0]
        for op in [
                ['edge',0,0,0,'end'],
                ['edge',0,4,1,'end'],
                ['state',0,1,4,0,1,2,0,'end'],
                ['state',0,1,2,0,1,2,4,'end'],
                ['edge',0,0,2,'end',2],
        ]:
            with self.subTest(op=op),self.assertRaises(ValueError):
                app.checked(obj,[op])

    def test_irregular_lengths(self):
        base=dict(graph=[[1,0,0,0],[1,0,0,0]],labels=[0,1])
        paid=app.Tasks.pack([([],[0]),([0],[0,1]),([0,1],[0,1,0])])
        bank=app.Programs.start(base)
        head=app.measure(bank,paid).head
        self.assertEqual(app.utility(bank,head,paid).tolist(),[1.])
        paid.x[0,:]=3
        paid.x[1,1]=2
        self.assertEqual(app.utility(bank,head,paid).tolist(),[1.])
        self.assertEqual(app.measure(bank,paid).visits[0].tolist(),[4,2,0])

    def test_missing_initial_lamp(self):
        base,rows,goals=r.special()[0]
        rows[0][1][0]=2
        data,counts=app.examples(base,rows,goals)
        self.assertIsNone(data)
        self.assertEqual((counts['first'],counts['second']),(0,0))

    def test_copy_pool(self):
        b=dict(graph=[[0,1,2,0] for _ in range(3)],labels=[0,1,1])
        rows=[([1,1],[0,1,1]),([2],[0,1]),([0],[0,1])]
        data=r.actions((b,rows,rows))
        ops=[w for w in data if w[0]=='state']
        self.assertEqual(len(ops),1)
        self.assertAlmostEqual(data[ops[0]][0][11],np.log1p(1.5)/4,places=7)

    def test_reward_mutation(self):
        original=app.examples
        for arm in range(2):
            def mutate(*args):
                data,stats=original(*args)
                data[1][0,arm]+=.125
                return data,stats
            with self.subTest(arm=arm),patch.object(app,'examples',mutate):
                with self.assertRaisesRegex(ValueError,'return after refit'):
                    r.scalar(*r.special()[0],Counter())

    def test_feature_mutation(self):
        original=app.features
        def mutate(*args):
            out=original(*args)
            out[0,11]+=.1
            return out
        with patch.object(app,'features',mutate),self.assertRaisesRegex(ValueError,'features'):
            r.scalar(*r.special()[0],Counter())


if __name__=='__main__':
    unittest.main()
