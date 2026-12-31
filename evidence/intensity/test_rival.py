"""Synthetic tests of an independent intensity inverse, with no study records."""
from itertools import product
import json
import unittest
import numpy as np
if __package__:
    from . import rival,rival_draws as r
else:
    import rival,rival_draws as r


def reference(x,p):
    out = []
    for line in x:
        columns = [np.ones(8)]
        for m,j,w in p:
            z = [0]*4
            values = []
            for token in line:
                q = 0 if token==0 else sum(v if ((token-1)>>i)&1 else -v for i,v in enumerate(w))
                past = z[-j] if j else 0
                values.append([q*q,q*q+past*past,(q-past)**2,(q+past)**2][m])
                z.append(q)
            columns.append(values)
        out.extend(np.column_stack(columns))
    return np.array(out)


def exact_box(M,y):
    # All free/upper/lower configurations, independent elimination by SVD.
    lo,hi = np.array([-240,.65,.65]),np.array([240,1.35,1.35])
    best = np.inf
    for state in map(np.array,product([-1,0,1],repeat=3)):
        v = np.where(state<0,lo,np.where(state>0,hi,0))
        v[state==0] = np.linalg.lstsq(M[:,state==0],y-M@v,rcond=None)[0]
        if ((lo<=v)&(v<=hi)).all():
            best = min(best,np.sum(np.square(y-M@v))/(2*160**2))
    return best


class Rival(unittest.TestCase):
    def test_signal(self):
        for k in (-2,-1,0,1,2):
            p,x,*_ = r.draw(20398,'gaps',k)
            self.assertTrue(np.array_equal(r.features(x,p),reference(x,p)))

    def test_alias_and_separation(self):
        u = [4]*12
        v = [4,-4]*6
        a,b = [[1,2,u],[1,4,v]],[[2,2,u],[3,4,v]]
        x = [[4096,0,0,0,0,0,0,0]]
        self.assertTrue(np.array_equal(reference(x,a),reference(x,b)))
        x[0][2] = 4096
        self.assertEqual(reference(x,b)[2,1],0)
        self.assertEqual(reference(x,a)[2,1],4608)
        x[0][2] = 1
        self.assertEqual(reference(x,b)[2,1],9216)
        self.assertEqual(reference(x,a)[2,1],4608)

    def test_losses_and_sign(self):
        for k,n in ((-1,16),(1,16),(2,32)):
            _,x,y,*_ = r.draw(21347,'dense',k)
            X,Y=x[:n].tolist(),y[:n].tolist()
            ans = rival.solve_both(X,Y)
            r.check(ans)
            json.dumps(ans,allow_nan=False)
            w=ans['work']
            for tag,q in (('peak_loss','peak'),('chosen_loss','distilled')):
                exact = exact_box(reference(X,ans[q]),w['sign']*y[:n].ravel())
                self.assertAlmostEqual(exact,w[tag],places=7)
            self.assertEqual(ans['distilled'],rival.solve(X,(-y[:n]).tolist()))

    def test_illegal(self):
        _,x,y,*_ = r.draw(9216,'dense',0)
        for xx,yy in ((x[:17],y[:17]),(x.astype(float),y),(x,y[:16]),(x,y*float('nan')),
                      (x+1,y),(x-1,y)):
            with self.assertRaises(ValueError):
                rival.solve(xx,yy)


if __name__=='__main__':
    unittest.main()
