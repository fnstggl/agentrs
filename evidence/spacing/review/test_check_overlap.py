"""Small adversarial checks for the split-half optimization."""
from random import Random
import unittest

if __package__:
    from . import check_overlap as c
else:
    import check_overlap as c


class TestOverlap(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(len(c.Q),1820)
        self.assertEqual(c.witness(0),65535)
        self.assertEqual(c.witness((1<<1820)-1),7)
        self.assertEqual(c.witness(1),65535-8)
        self.assertEqual(c.witness(1+(1<<1819)),65535-8-32768)

    def test_mixed(self):
        rng=Random(3885)
        for n in (2,9,19,105,470,1500):
            edges=rng.sample(range(1820),n)
            conflict=sum(1<<j for j in edges)
            remaining=range(65536)
            for j in edges:
                forbidden=c.Q[j]
                remaining=[s for s in remaining if s&forbidden!=forbidden]
            self.assertEqual(c.witness(conflict),max(remaining,key=int.bit_count))

    def test_damaged(self):
        good=dict(loss=1,passing=1,subsets=[247],masks=c.w.sha(['1']))
        self.assertEqual(c.compare(good,8,[1],[247])['loss'],1)
        for k,e in [('masks',c.w.sha(['01'])),('loss',0),('passing',0),('subsets',[254])]:
            with self.assertRaises(ValueError):
                c.compare({**good,k:e},8,[1],[247])


if __name__=='__main__':
    unittest.main()
