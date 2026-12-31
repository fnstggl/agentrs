"""Adverse and structural tests for independent envelope and path arithmetic."""
from copy import deepcopy
import unittest
import numpy as np
if __package__:
    from . import check_walk as C,check_reach as R
else:
    import check_walk as C,check_reach as R


class Tests(unittest.TestCase):
    def test_all_moves(self):
        for k in ('Fade','Trail'):
            s=R.W.world(R.W.FIRST,k)[0]
            ops,array=R.P.construction(s)
            for i in range(len(ops)):
                for m in range(4):
                    got=C.sequence(s,ops,[16*i+4*m+1])
                    expected=array[1+i+min(m,2)*len(ops)]
                    self.assertEqual(R.P.array(got).tolist(),expected.tolist())

    def test_simulator(self):
        rows=np.random.default_rng(79305).integers(8192,size=(20,16))
        for k in R.W.KINDS:
            s=R.W.world(R.W.FIRST,k)[0]
            z=R.many(R.P.array(s)[None],rows)
            expected=R.W.signal(s,rows)[0]
            self.assertEqual(z.ravel().tolist(),expected.ravel().tolist())

    def test_trace_corruption(self):
        t,b,w=[R.W.archive(R.W.HERE,s+'-plain')[3] for s in ('buy','base','walk')]
        a=b['arms']['reheat-minimum']['s']
        x=np.array(t['x'][:16],np.int32)
        y=np.array(t['y'][:16],np.float64)
        actions,_=R.P.construction(a)
        h=w['arms']['uniform']['work']
        advice=np.zeros(len(actions))
        C.replay(t,x,y,a,actions,advice,h)
        for k in ('trace','best','orders','sequence','prior'):
            wrong=deepcopy(h)
            wrong[k]=None
            with self.assertRaises(ValueError):
                C.replay(t,x,y,a,actions,advice,wrong)

    def test_episode_tamper(self):
        t,b,w=[R.W.archive(R.W.HERE,s+'-active')[4] for s in ('buy','base','walk')]
        a=b['arms']['reheat-minimum']['s']
        x=np.array(t['x'][:16],np.int32)
        y=np.array(t['y'][:16],np.float64)
        actions,_=R.P.construction(a)
        h=w['arms']['uniform']['work']
        y[0,1]+=1.
        with self.assertRaises(ValueError):
            C.replay(t,x,y,a,actions,np.zeros(len(actions)),h)
