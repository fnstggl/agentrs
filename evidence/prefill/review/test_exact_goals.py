"""Closed forms for the paired memory recurrence."""
import unittest
if __package__:
    from . import exact_goals as e
else:
    import exact_goals as e


class Histograms(unittest.TestCase):
    def test_identity_and_empty(self):
        for mode in (False,True):
            for size in (1,6,15):
                self.assertEqual(e.table(mode,mode,size,size,size)[:2],(e.D//21,e.D//21))
        self.assertEqual(e.table(False,True,0,0,0),(e.D//21,e.D//21,0,0))

    def test_one_vs_empty(self):
        # Last is zero if untouched or if the most recent argument is zero.
        for n in (1,7,15):
            ways=sum(147**(10-h)*(7*(21-n))**h for h in e.LENGTHS)
            rest=e.D//21-ways
            self.assertEqual(e.table(False,False,n,0,0),
                             (ways+rest//7,ways+2*(rest//7),rest//7,0))
            # Total is zero only if every matched value was zero.
            zero=sum(147**(10-h)*(147-6*n)**h for h in e.LENGTHS)
            self.assertEqual(e.table(True,False,n,0,0)[0],zero)

    def test_symmetry(self):
        self.assertEqual(e.table(True,False,5,2,1),e.table(False,True,2,5,1))
        with self.assertRaises(ValueError):
            e.table(True,False,14,13,2)


if __name__=='__main__':
    unittest.main()
