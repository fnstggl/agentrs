import unittest
import numpy as np
from math import comb
from .pool import marginals,threshold,release,columns
from .review.support import activation
from .grade import predict
from .buy import collect


class Margins(unittest.TestCase):
    def test_counts(self):
        p=marginals()
        _,_,c,q=activation()
        for i,j in np.ndindex(*p.shape):
            self.assertEqual(p[i,j],q[i,j]/(comb(12,i)*comb(18,j)))
        for n in range(31):
            self.assertEqual(int(c[n]*2>=comb(30,n)),int(n>=14))
        for scale in (5,6):
            self.assertEqual(threshold(p,scale)[0],18*scale+1)

    def test_deployed(self):
        for m in (1,2):
            t=collect([m,list(range(30))],1,'uniform',521)
            for method in ('mass','role'):
                z=release(t['x'],t['y'],method)
                a,b,cut=z['spec'][1]
                new,old=np.split(columns(t['x']),2,axis=1)
                expected=new@b>=np.array(cut)[old@a]
                result=predict(z['raw'],t['x']).ravel()
                np.testing.assert_array_equal(result,expected)
                if m==2 and method=='role':
                    self.assertEqual(sum(a),72)
                    self.assertEqual(sum(b),108)
                    self.assertEqual(sum(z['work']['votes']),12*z['work']['draws'])
