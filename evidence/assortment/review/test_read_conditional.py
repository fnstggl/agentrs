"""Mutation tests for exposed conditional assignment checks."""
import unittest
import numpy as np
if __package__:
    from . import read_conditional as c
else:
    import read_conditional as c


class Conditional(unittest.TestCase):
    def test_overdraw(self):
        trial=np.array([[0,0],[1,1],[0,0],[1,1]])
        bins=np.array([[6,0],[0,6],[1,5],[2,4]])
        y=np.pad(bins,((0,0),(0,6)))
        pairs=np.zeros((128,2),int)
        w=dict(anchors=pairs.tolist(),overdraw=128,
               updates=[[None,None,c.seal(col,'<u2')] for col in pairs.T])
        result=c.residual(trial,y,w,w)
        self.assertEqual(result[0,2].tolist(),[-1,5,0,0,0,0,0,0])
        self.assertEqual(result[0,3].tolist(),[2,2,0,0,0,0,0,0])
        with self.assertRaises(ValueError):
            c.residual(trial,y,dict(w,overdraw=1),w)
        pairs[0,0]=1
        with self.assertRaises(ValueError):
            c.residual(trial,y,dict(w,anchors=pairs.tolist()),w)

    def test_uniform(self):
        n=4
        x=np.zeros((n,1),int)
        ids=np.zeros((128,512),int)
        residual=np.zeros((128,n,8),int)
        residual[:,:,0]=4
        draws=np.zeros((12,128,8))
        row=[c.seal(np.zeros((128,8)),'<u2'),c.seal(np.full((128,8),4),'u1'),
             c.seal(np.zeros(128),'<u2')]
        w=dict(corrections=[],conditional=c.seal(np.full((128,512),1/512)),updates=[row]*6)
        c.controls(x,residual,ids,draws,'uniform',w)
        w['updates'][-1]=[row[0],row[0],row[2]]
        with self.assertRaises(ValueError):
            c.controls(x,residual,ids,draws,'uniform',w)


if __name__=='__main__':
    unittest.main()
