"""Synthetic controls for the two-register observability checks."""
import unittest
from itertools import product
if __package__:
    from . import capture_check as c
else:
    import capture_check as c


class Tests(unittest.TestCase):
    def test_lemma(self):
        self.assertEqual(c.lemma(),dict(triggers=32,strict_positive=174,negative_possible=3666,
                         ordered_checks=439920,exceptions={'max with sub':40},
                         full_rows=117649,nonzero_rows=46656))

    def test_twins(self):
        allpos=['min',0,['min',1,2]]
        plus=['add',0,1]
        minus=['sub',0,1]
        high=['max',0,1]
        extra=['min',3,['min',4,5]]
        sets=[[(allpos,plus),(extra,['add',3,4])],
              [(allpos,plus),(allpos,high)],
              [(['add',['add',0,1],2],high),(allpos,minus)],
              [(['add',['add',0,1],2],high),(['min',minus,2],minus)],
              [(allpos,minus),(allpos,['sub',1,0])],
              [(['min',['sub',0,1],2],['sub',1,0]),(extra,['sub',4,3])]]
        for parts,s in product(sets,(-1,1)):
            a,b=(c.program(parts,k) for k in ('guard','copy'))
            for initial in c.raw_tests()[:2]:
                self.assertEqual(c.trace(a,initial,s),c.trace(b,initial,s))
            word=c.distinguish(parts)
            self.assertEqual(len(word),8)
            self.assertNotEqual(c.trace(a,word,s)['replies'],c.trace(b,word,s)['replies'])
            for t in (a,b):
                self.assertIsNone(c.detect_raw([c.trace(t,w,s)['replies'] for w in c.raw_tests()]))

    def test_raw(self):
        self.assertEqual(len(c.raw_tests()),14)
        for j,s in product(range(6),(-1,1)):
            self.assertEqual(c.detect_raw([[s*r[j] for r in log] for log in c.raw_tests()]),[j,s])

    def test_equivalent(self):
        a,b=c.equivalent()['controllers']
        row=[1,3,2,0,0,0]
        for sign in (-1,1):
            for w in product(([3]*6,c.Z,row,[2,2,-1,3,2,1]),repeat=3):
                self.assertEqual(c.trace(a,w,sign)['replies'],c.trace(b,w,sign)['replies'])

    def test_delay(self):
        for example in c.masked()['examples'].values():
            for padding in (0,2,6,20,100):
                word=lambda q:[q['first']]+[c.Z]*padding+[example['last']]
                answers=[c.trace(example['program'],word(q))['replies'] for q in example['cases']]
                self.assertEqual(answers[0][:-1],answers[1][:-1])
                self.assertEqual([r[-1] for r in answers],[1,2])


if __name__=='__main__':
    unittest.main()
