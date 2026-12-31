import ctypes as C
import os
import unittest
import numpy as np
if __package__:
    from . import alt, alt_check as check
else:
    import alt, alt_check as check


class Challenger(unittest.TestCase):
    def test_packed(self):
        lib=C.CDLL(os.environ.get('AFTERGLOW_ALT_LIB','work/.cache/afterglow/alt.so'))
        fn=lib.alt_trace
        fn.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_void_p]
        fn.restype=C.c_int
        for j in range(20):
            x,_,_,_,_,rows,links=check.synthetic(100+j)
            x=np.ascontiguousarray(x,np.int32)
            for m in range(4):
                spec=[m,rows if m>=2 else [rows[0][:5]] if m==1 else [],links if m==3 else []]
                p=np.zeros(86,np.int32)
                p[0]=m
                if m:
                    p[1:81 if m>=2 else 6]=np.array(spec[1]).ravel()
                if m==3:
                    p[81:]=links
                y=np.zeros_like(x)
                self.assertEqual(fn(p.ctypes.data,32,x.ctypes.data,y.ctypes.data),1)
                np.testing.assert_array_equal(y,check.raw(spec,x))

    def test_routes(self):
        x,*_=check.synthetic(501)
        for s in ([0,[],[]],[1,[[2,0,4,3,1]],[]]):
            y=1.5-check.raw(s,x)
            pick,work=alt.solve(x,y)
            self.assertEqual(pick,s)
            self.assertEqual(work['minimum'],pick)
            self.assertEqual(work['medoid'],pick)
            self.assertEqual(work['evaluations'],120)
            self.assertEqual(work['sign'],-1)

    def test_replay(self):
        x,g,b,noise,_,rows,links=check.synthetic(502)
        y=g*check.raw([3,rows,links],x)+b+noise
        r,work=alt.solve(x[:16],y[:16])
        self.assertEqual((r,work),alt.solve(x[:16],y[:16]))
        for s,want in zip((work['minimum'],work['medoid'],r),work['losses']):
            self.assertAlmostEqual(check.objective(s,x[:16],y[:16]),want,places=6)
        self.assertEqual(work['snapshots'],256)
        self.assertGreater(work['exchanges'],0)

    def test_shape(self):
        with self.assertRaises(ValueError):
            alt.solve([[31]*6]*16,[[0.]*6]*16)
        x,*_=check.synthetic(503)
        with self.assertRaises(ValueError):
            alt.solve(x,np.full(x.shape,np.nan))
