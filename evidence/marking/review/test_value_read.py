"""Independent path replay fixtures for the practice labels."""
from io import BytesIO
from itertools import permutations
import os
import unittest
import numpy as np
if __package__:
    from . import value_read as q
else:
    import value_read as q


def recurrence(a,b):
    # Direct test for every possible start and interval ending at t.
    a,b=np.broadcast_arrays(a,b)
    out=np.zeros_like(a)
    for t in range(8):
        for k in range(t):
            out[...,t]|=a[...,k]&~b[...,k+1:t].any(axis=-1)
    return out


class Practice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib=q.library(os.environ.get('VALUE_PATH_LIB',q.LIBRARY))

    def test_edit_bank(self):
        x,y=q.draw(9801,10)
        data,ties,_,later=q.example(self.lib,x,y,15)
        m=0
        g,r=map(int,data['rows'][m])
        i,j,k,l=list(permutations(range(12),4))[r]
        truth=(y^y[0,0]).astype(bool)
        flags=((x[None,:,:]>>np.arange(12)[:,None,None])&1).astype(bool)
        a,b=flags[i]&~flags[j],flags[k]&~flags[l]
        terms=np.stack([u&~v for u,v in permutations(flags,2)])
        f=np.concatenate([flags,~flags,terms,~terms])
        p=recurrence(a,b)&flags[g]
        for loc,values in enumerate((p&f,flags[g]&recurrence(a&f,b),
                                     flags[g]&recurrence(a,b|f))):
            self.assertFalse((values&~p).any())
            masked=np.concatenate([p[None],values])^truth
            errors=masked[:,:16].sum(axis=(1,2))
            wins=np.flatnonzero(errors==errors.min())
            first,last=wins[0],wins[-1]
            self.assertEqual(len(wins),ties[m,loc])
            self.assertEqual(data['edits'][m,loc].tolist(),[first-1,int(errors.min()),int(errors[0])])
            self.assertEqual(data['loss'][m,loc],int(masked[first,16:].sum()))
            self.assertEqual(later[m,loc],int(masked[last,16:].sum()))

    def test_later_reply_and_flip_isolation(self):
        x,y=q.draw(9801,250)
        selected=q.example(self.lib,x,y,172)[0]
        other=y.copy()
        other[16:]^=1
        changed=q.example(self.lib,x,other,172)[0]
        flipped=q.example(self.lib,x,1-y,172)[0]
        for name,value in selected.items():
            np.testing.assert_array_equal(changed[name],128-value if name=='loss' else value)
            np.testing.assert_array_equal(flipped[name],value)
        x[16:]=0
        changed=q.example(self.lib,x,y,172)[0]
        for name in ['features','coverage','edits','rows']:
            np.testing.assert_array_equal(changed[name],selected[name])

    def test_static_blank(self):
        x=np.zeros((32,8),dtype=np.uint16)
        x[1]=4095
        y=np.ones((32,8),dtype=np.uint8)
        data,ties,_,_=q.example(self.lib,x,y,135)
        self.assertEqual(data['coverage'].tolist(),[[142560,24]])
        np.testing.assert_array_equal(data['rows'][:12,1],np.arange(12))
        self.assertTrue((data['edits'][:,:,0]==-1).all())
        self.assertTrue((ties==289).all())
        self.assertFalse(data['loss'].any())
        y[1,0]=0
        with self.assertRaises(ValueError):
            q.example(self.lib,x,y,135)

    def test_corrupt_bytes(self):
        x=np.arange(12,dtype=np.int64)
        temp=BytesIO()
        temp.stem='fixture'
        np.savez(temp,record=q.canonical({'data':1}),x=x)
        temp.seek(0)
        q.validate_npz(temp,{'x':x},{'data':1})
        temp.seek(0)
        with self.assertRaises(ValueError):
            q.validate_npz(temp,{'x':x+1},{'data':1})


if __name__=='__main__':
    unittest.main()
