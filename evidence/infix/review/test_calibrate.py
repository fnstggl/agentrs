"""Synthetic challenges. No production device or generated evaluation inputs."""
from itertools import product
import unittest
if __package__:
    from . import calibration_check as audit
else:
    import calibration_check as audit
c=audit.c


class Calibration(unittest.TestCase):
    def test_local(self):
        self.assertEqual(audit.local()['covered'],559873)
        for u,v in product(range(7),repeat=2):
            if (u,v) not in set(map(tuple,audit.local()['anchor'])):
                with self.assertRaises(ValueError):
                    c.start(u,v)

    def test_relabeling(self):
        # Change every target permutation, including the subtraction reference.
        for j,mode,s,all_keys in product(range(6),c.LAWS,(False,True),(False,True)):
            table=list(range(21))
            for f in range(7):
                levels=c.RANKS[(j+f)%6]
                for i,r in zip(audit.group(f),levels,strict=True):
                    table[i]=7*r+f
            audit.trial(mode,table,s,all_keys)
        for rotate in range(21):
            table=[(j+rotate)%21 for j in range(21)]
            for mode in (*c.LAWS,'immediate'):
                audit.trial(mode,table,True,False)

    def test_neutral(self):
        # Against every pair of levels and every shorter context at the seam,
        # including equal-level right association and a long unfinished stack.
        table=list(range(21))
        for mode in (*c.LAWS,'immediate'):
            for f,g in product(range(21),repeat=2):
                stream=[2,7*(f+1)+5,7*(g+1)+1]
                before=audit.evaluate(mode,table,stream)
                for key in (j for j in range(21) if j%7 in (1,2,3,4)):
                    token=7*(1+key)
                    self.assertEqual(audit.evaluate(mode,table,stream+[token]*3),before)
        counts=audit.proof()['ordered_witnesses']
        self.assertGreaterEqual(min(counts[i][j] for i,j in product(range(7),repeat=2) if i!=j),55)

    def test_hidden_state(self):
        priority,pending=audit.examples()
        self.assertEqual(priority['after']['priority'],[0,3])
        self.assertEqual(pending['after']['pending'],[5,0])
        self.assertEqual(pending['after']['priority'],[0,0])

    def test_bad_replies(self):
        for bad in (0,2,3,4,6,7,False):
            with self.assertRaises(ValueError):
                c.identify(lambda x:bad)
        with self.assertRaises(ValueError):
            c.identify(lambda x:1)


if __name__=='__main__':
    unittest.main()
