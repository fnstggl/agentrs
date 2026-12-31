"""Paid-only controls, bounded fits and a direct neighborhood reference."""
from itertools import combinations,product
from copy import deepcopy
import json
import unittest
import numpy as np
if __package__:
    from . import refine
else:
    import refine
from intensity import rival,rival_draws as source
from intensity.test_rival import reference,exact_box


def neighborhood(spec,x,y):
    def objective(edits):
        u=deepcopy(spec)
        for h,v in edits:
            u[h//12][2][h%12]+=v
            if abs(u[h//12][2][h%12])>8:
                return np.inf
        return exact_box(reference(x,u),y)
    old=objective([])
    singles=[objective([(h,v-spec[h//12][2][h%12])]) for h in range(24) for v in range(-8,9)]
    pairs=[objective([(h,a),(i,b)]) for h,i in combinations(range(24),2) for a,b in product((-1,1),repeat=2)]
    return old,min(singles),min(old,min(pairs))


class TestRefine(unittest.TestCase):
    def test_local_cost(self):
        _,x,y,*_=source.draw(64204,'dense',2)
        x,y=x[:16],y[:16]
        before=rival.solve_both(x,y)
        fitted=refine.solve_both(x,y)
        w=fitted['work']
        self.assertFalse(w['static_control'])
        self.assertEqual(before['work']['peak_loss'],w['original_loss'])
        losses=neighborhood(before['peak'],x.tolist(),w['sign']*y.ravel())
        for key,cost in zip(('original_loss','single_loss','joint_loss'),losses,strict=True):
            self.assertAlmostEqual(w[key],cost,places=7)
        self.assertGreaterEqual(w['single_loss']+1.e-8,w['peak_loss'])

    def test_gains(self):
        for k in (-1,0,1,2):
            _,x,y,*_=source.draw(60316,'dense',k)
            ans=refine.solve_both(x.tolist(),y.tolist())
            json.dumps(ans,allow_nan=False)
            w=ans['work']
            self.assertLessEqual(w['peak_loss'],w['quantized_loss']+1.e-8)
            self.assertLessEqual(w['quantized_loss'],min(w['single_loss'],w['joint_loss'])+1.e-8)
            for name,key in [('peak','peak_loss'),('distilled','chosen_loss')]:
                exact=exact_box(reference(x,ans[name]),w['sign']*y.ravel())
                self.assertAlmostEqual(exact,w[key],places=7)
            self.assertLessEqual(w['inside'],w['draws'])
            self.assertEqual(w['draws']%256,0)
            self.assertLessEqual(w['effective'],w['integrals']+1.e-8)
            self.assertEqual(w['proposals'],w['sweeps']*24*17)

    def test_isolation(self):
        a,x,y,*_=source.draw(74932,'isolated',1)
        b,z,v,*_=source.draw(74932,'isolated',2)
        self.assertNotEqual(a,b)
        self.assertTrue(np.array_equal(x,z) and np.array_equal(y,v))
        first=refine.solve_both(x[:16],y[:16])
        self.assertTrue(first['work']['isolated'])
        self.assertEqual(first['distilled'],refine.solve(z[:16],v[:16]))

    def test_validation(self):
        x=np.zeros((16,8),'i8')
        for w,v in ((x,x),(x[:2],x[:2]),(x,x[:3]),(x,x.astype(float)+np.inf)):
            with self.assertRaises(ValueError):
                refine.solve(w,v)


if __name__=='__main__':
    unittest.main()
