"""Independent old-state, intervention and name-separation fixtures."""
import unittest
from itertools import product
if __package__:
    from . import terms_read as t,rollup_read as r
else:
    import terms_read as t,rollup_read as r
m=t.m


class Terms(unittest.TestCase):
    def test_delayed(self):
        words=[[],[0],[0,3],[0,3,1],[0,3,1,2]]
        terms=[[9,7],[25,7]]*3
        main,z,c=t.evaluate(terms,words)
        self.assertEqual(z,[0,0,0,3,3])
        sham,y,d=t.evaluate(t.revised(terms,'sham'),words)
        self.assertNotEqual(main,sham)
        self.assertEqual(y,z)
        self.assertEqual(c['nodes'],d['nodes'])
        _,w,_=t.evaluate(t.revised(terms,'cut'),words)
        self.assertEqual(w,[0,0,6,6,0])
        self.assertEqual(t.revised([list(t.START)]*6,'cut'),[list(t.START)]*6)

    def test_word_classes(self):
        words=list(product(range(6),repeat=3))
        for r0 in range(64):
            p=[r0,7]
            a,_,_=t.evaluate([p]*6,words)
            self.assertRaises(ValueError,t.build,[[r0,1024]]*6)
            self.assertNotEqual(a,b'')

    def test_product(self):
        # On a common support, two last-on-bound-key readers draw
        # the same fair flag whenever at least one key is present.
        expected=.5*sum(1-.7**n for n in range(12,19))/7
        self.assertAlmostEqual(r.joint((25,7),(25,7)),expected)
        self.assertLess(r.joint((9,7),(25,7)),expected)
        self.assertEqual(r.joint((0,7),(25,7)),0)
        self.assertEqual(r.joint((21,7),(45,28)),r.joint((45,28),(21,7)))

    def test_controls(self):
        self.assertEqual(r.name('search','random'),'random')
        self.assertEqual(r.name('learned','random'),'random_pair')
        self.assertEqual(t.intervention_test(),28160)


if __name__=='__main__':
    unittest.main()
