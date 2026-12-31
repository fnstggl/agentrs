"""Local checks of practice custody and rule behavior."""
from copy import deepcopy
from itertools import product
from unittest import TestCase
import numpy as np
try:
    from . import learning_check as a
except ImportError:
    import learning_check as a


class TestLearningCheck(TestCase):
    def test_grammar(self):
        r=a.grammar()
        self.assertEqual(len(set(map(a.values,r))),150)
        self.assertEqual(r,a.code.grammar())
        self.assertEqual(len(a.transition_shape('Queue')['equations']),3)
        self.assertEqual(len(a.transition_shape('Flexible')['equations']),1)

    def test_no_law_or_later_label_in_features(self):
        mode,x=a.design(0)
        y=[8,10]+[15 if j%3 else 8 for j in range(12)]+[12]*18
        for j in (1,16,31):
            altered=y.copy()
            altered[j]*=-10
            before=a.decode(x,y)
            after=a.decode(x,altered)
            for aa,bb in zip(before[:4],after[:4],strict=True):
                np.testing.assert_array_equal(aa,bb)
        with self.assertRaises(ValueError):
            a.episode(0,[mode,x,y])
        other=deepcopy(x)
        other[1]=[[],[]]
        with self.assertRaises(ValueError):
            a.episode(0,[mode,other,y])

    def test_direct_assignment(self):
        masks=[list(w) for n in range(4) for w in product((0,1),repeat=n)]
        relation=np.array([[1,1],[0,1]],bool)
        for law,k in enumerate(('Queue','Flexible')):
            for x,y in product(masks,repeat=2):
                self.assertEqual(a.price_count(x,y,law),a.av.count(k,[x,y],relation))

    def test_empty_likelihood_is_flat(self):
        e=a.estimate(np.zeros((30,len(a.grammar()))))
        self.assertAlmostEqual(e.sum(),1.)
        self.assertEqual(max(e),min(e))
