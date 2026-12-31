"""Calibration, control, commitment and block checks."""
import unittest
from collections import Counter
from itertools import product
from plotter.review import rival
from plotter.review.rival_check import read,check_basis,trial


class TestRival(unittest.TestCase):
    def test_line(self):
        self.assertEqual(check_basis(),1304)

    def test_pair_script(self):
        for m in (2,3):
            code=list(map(int,rival.PAIRS[m-2]))
            classes={}
            for a,b in product(range(1,49),repeat=2):
                if a==b or {a,b}&{1,7}:
                    continue
                v=read(m,[1,7,a,b],code,0)
                key=rival.pack(v,0)
                self.assertNotIn(key,classes)
                classes[key]=[a,b]
            self.assertEqual(len(classes),2070)
            for response in sorted(classes)[::67]:
                out=rival.candidates(m,2,code,response,Counter())
                self.assertEqual(out,[classes[response]])

    def test_controls(self):
        for m,h in product((0,1),(0,1)):
            data=rival.active(lambda w:read(m,[],w,h))
            for n in (16,32):
                result,_=rival.solve(data['x'][:n],data['y'][:n])
                self.assertEqual(result,[m,[]])

    def test_choice(self):
        z=trial(3,639560,True)
        self.assertEqual(z['pre16']['count'],2)
        self.assertEqual(z['pre16']['pairs'],2)
        for fit in z['caps'].values():
            self.assertTrue(fit['correct'])
            self.assertEqual(fit['fit']['count'],1)


if __name__=='__main__':
    unittest.main()
