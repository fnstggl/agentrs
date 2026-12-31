import unittest
import numpy as np
from . import walk,editor,credit,host,buy,search


class Walk(unittest.TestCase):
    def test_reconstruct(self):
        for k in ('Fade','Trail'):
            d=host.device(845,k)
            s=host.device(654,k)[0]
            t=buy.collect(4,'plain',host.meter(d,host.noise(845)))
            a=editor.candidates(s)
            z=np.arange(len(a),dtype=float)
            q,w=walk.chain(s,t['x'],t['y'],a,z)
            self.assertEqual((q,w),walk.chain(s,t['x'],t['y'],a,z))
            row=search.pack(s)
            for op in w['sequence']:
                r=credit.compose(row[None],a[None,op//16:op//16+1])
                row=r[0,min(op//4%4+1,3)]
            self.assertEqual(q,search.unpack(row))
            self.assertEqual(w['evaluations'],12*1601)

    def test_arms(self):
        d=host.device(636,'Trail')
        t=buy.collect(2,'plain',host.meter(d,host.noise(636)))
        a=editor.candidates(d[0])
        self.assertRaises(ValueError,walk.chain,d[0],t['x'],t['y'],a[::-1],np.zeros(len(a)))
        self.assertRaises(ValueError,walk.chain,d[0],t['x'],t['y'],a,np.full(len(a),np.nan))
        self.assertIsNone(walk.prepare(0,[0,[],[]],t['x'],t['y']))
