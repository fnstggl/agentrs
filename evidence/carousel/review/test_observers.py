"""Small adverse fixtures independent of the public panel."""
from copy import deepcopy
import unittest
import numpy as np
if __package__:
    from . import read_single as read, search_read as search
    from .check_single import s, response
else:
    import read_single as read, search_read as search
    from check_single import s, response


class Audit(unittest.TestCase):
    def test_single_receipts(self):
        cols=[[v]*6 for v in (0,1,-1,1,-1,1,-1,0)]
        row=s.buyer(lambda w:response(w,cols,'Direct',0))
        row.update(moves=256,broadcasts=160,sites=32,resets=32,replies=32,
                   extra_moves=0,sha=read.digest([row['x'],row['y']]),
                   seals=[e['prefix'] for e in row['events']])
        menu=read.options()
        read.check(row,menu)
        for key,val in [('order_scores','a'*64),('display',[0.]*7),('ties',-1)]:
            changed=deepcopy(row)
            changed['events'][8][key]=val
            with self.assertRaises(ValueError):
                read.check(changed,menu)

    def test_dwell(self):
        cols=[[0]*6]+[[1,-1,0,0,0,0]]*7
        table=np.array(cols[1:]).T.ravel().tolist()
        words=[[0,0,0,1,1,1],[0,0,1,0,1,1]]
        want=[[response(w,cols,rule,0) for w in words] for rule in ('Direct','Yield','Dwell')]
        rows=[[mode]+table for mode in range(3)]
        self.assertEqual(want[-1],[3,2])
        self.assertEqual(search.simulate(rows,words).tolist(),want)
        self.assertEqual(search.error(rows,words,[3,2])[-1],0)
        self.assertEqual(search.error(rows,words,[3,0])[-1],6)


if __name__=='__main__':
    unittest.main()
