import unittest
import numpy as np
from lab.interval_fit import Tape,TERMS,FIXED,WIRES,fit,decode,candidates
from lab.intervals import trace,build
from lab.rollup import predict,orientation
from .feasibility import dense
from .host import labels


class Replacement(unittest.TestCase):
    def test_all_fields(self):
        x = np.asarray(dense(63857))
        y = np.asarray(labels(63857,'feedback',x.tolist()))
        tape = Tape(x,y)
        self.assertEqual(len(TERMS),3075)
        self.assertEqual(len(FIXED),2592)
        self.assertEqual(len(WIRES),12)
        initial = [4,1357,729,0,-1,2]
        for i in range(5):
            a = candidates(initial,i)
            results = tape.slate(a)
            for j in range(0,len(a),max(len(a)//12,1)):
                program = decode(a[j])
                z = trace(program,x)
                np.testing.assert_array_equal(orientation(z,y)[1],results[j])
                if j==0:
                    np.testing.assert_array_equal(predict(build(program).dump(),x),z)

    def test_stops(self):
        x = dense(634647)[:16]
        for k in ('keep','invert','cascade','feedback'):
            t,log = fit(x,labels(634647,k,x))
            for history in log['starts']:
                e = min(history['cost'])
                for step in history['moves']:
                    f = min(step['errors'])
                    self.assertLessEqual(f,e)
                    self.assertEqual(f<e,step['before']!=step['after'])
                    e = f
                self.assertLessEqual(log['best_paid'],e)
            if k in ('keep','invert'):
                self.assertEqual(t['local'],0)
                self.assertEqual(log['starts'],[])

    def test_bad_argument(self):
        x = dense(634647)[:16]
        s = Tape(x,labels(634647,'keep',x))
        for t in ([1,1,1,1,3,0],[2,3,4,5,1,3],[-1,0,0,0,0,1]):
            with self.assertRaises(ValueError):
                s.slate([t])
