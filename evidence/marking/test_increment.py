import unittest
import numpy as np
from .increment import incremental,pad,update
from .edits import signals,proposals,parents
from .records import read,FIRST


class Cumulative(unittest.TestCase):
    def test_recompute_all_fragments(self):
        for b in ('uniform','ent'):
            t=read('tapes-'+b)[FIRST,'Sequence']
            state={}
            for n in (8,12,16,32):
                v,z,_,rows,loss,features,terms=incremental(t['x'][:n],t['y'][:n],state)
                r,d=parents(v,z)
                np.testing.assert_array_equal(rows,r)
                np.testing.assert_array_equal(loss,d)
                for a in (rows[:1],rows[-1:]):
                    inp=pad(np.stack(signals(v,a))[:,0])
                    for j in range(3):
                        want=proposals(v,z,a,terms,j)[0]
                        for prefix in (0,4,8,12,16):
                            if prefix>=n:
                                continue
                            past=b''
                            if prefix:
                                past=proposals(v[:,:prefix],z[:prefix],a,
                                               terms[:,:prefix],j)[0].astype(np.uint8).tobytes()
                            actual=update(n,(prefix,past),j,inp,pad(terms),pad(z))
                            np.testing.assert_array_equal(actual,want)
