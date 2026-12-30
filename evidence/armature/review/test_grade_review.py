"""Independent kinematic and record-integrity checks."""
from copy import deepcopy
from itertools import combinations
import unittest
import numpy as np

if __package__:
    from . import grade_review as a
else:
    import grade_review as a


class Pilot(unittest.TestCase):
    def test_fixed_witness(self):
        # Both requests end with net count zero on every motor.
        record=a.archive(0)[0][1]
        self.assertEqual(record['kind'],'play')
        rows=record['paths']['fixed']['paid']
        words=[[0,6,1,7,2,8],[3,9,4,10,5,11]]
        self.assertEqual([rows[i][0] for i in (8,11)],words)
        engine=a.Motion(words)
        old=engine.points(record['old'])[:,-1]
        expected=engine.points(record['target'])[:,-1]+record['offset']
        self.assertEqual(old.tolist(),[[-7,2,-8],[-7,2,-8]])
        self.assertEqual(expected.tolist(),[[-3,-4,-5],[-3,-5,-14]])
        self.assertEqual(expected.tolist(),[rows[i][1][-1] for i in (8,11)])
        self.assertEqual(np.abs(expected[0]-expected[1]).max(),9)

    def test_complete_cycles(self):
        def net(w):
            return [w.count(m)-w.count(m+6) for m in range(6)]
        self.assertEqual(sum(any(net(w)==net(z) and
            max(abs(a-b) for a,b in zip(y[-1],v[-1]))>2
            for (w,y),(z,v) in combinations(a.archive(h)[0][1]['paths']['fixed']['paid'][:16],2))
            for h in range(8)),7)

    def test_tampered_commit(self):
        row=a.archive(1)[0][0]
        paths=deepcopy(row['paths']['feedback'])
        paths['session']['commits'][0]['forecasts']='0'*64
        with self.assertRaisesRegex(ValueError,'forecast and commitment'):
            a.acquisition(row['old'],row['target'],row['offset'],'feedback',
                          a.stimuli(1)[0],paths)

    def test_tampered_graph(self):
        row=a.archive(1)[0][1]
        row['paths']['fixed']['frozen']['beam'][0][0]*=-1
        with self.assertRaisesRegex(ValueError,'lock'):
            a.verify_case(row,row['old'],row['target'],row['offset'],*a.stimuli(1))

    def test_grade_change(self):
        row=a.archive(0)[0][3]
        row['paths']['fixed']['scores']['32']['vote32']['correct']-=1
        with self.assertRaisesRegex(ValueError,'grade'):
            a.verify_case(row,row['old'],row['target'],row['offset'],*a.stimuli(0))

    def test_delayed_advance(self):
        links=[[3,[1,0,0],[0,2],1],[3,[1,0,0],[1,2],1]]+[
                [1,[0,0,0],[3],0] for _ in range(4)]
        motion=[[0,7,2,8,1,2]]
        expected=[[[2,0,0],[0,2,0],[1,1,0],[-1,1,0],[-1,1,0],[-1,1,0],[-2,0,0]]]
        self.assertEqual(a.Motion(motion).points(links).tolist(),expected)
        self.assertEqual(a.execute(a.assemble(links),motion).tolist(),expected)


if __name__=='__main__':
    unittest.main()
