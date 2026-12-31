import unittest
from copy import deepcopy
from .records import read
from .grade import grade,STAGES
from .support import check,bits,covers
from .service import extend,complete
from .constraints import aligned,infer
from .review.phrase_bounds import fixture,aliases


class Readback(unittest.TestCase):
    def test_support(self):
        for g in range(438800,438808):
            f=fixture(g)[0]
            rows=bits([[int(j in f[i]) for j in range(1,25)] for i in range(1,25)])
            self.assertEqual(check(g,rows),(6,*aliases(f)))
        self.assertEqual(covers((0,)*24),(0,0))

    def test_reject(self):
        key=438800,'Optimal'
        t=read('tapes-rival')[key]
        a=[read(s+'-rival')[key] for s in STAGES]
        goal=read('goals')[key]
        d=grade(t,goal,a)
        self.assertEqual(d['arms']['rival-cold']['32']['hits'],5632)
        for which in ('arm','prefix','source','price'):
            w,z=deepcopy(t),deepcopy(a)
            if which=='arm':
                z[-1]['arms']['rival']['raw']+=' '
            elif which=='prefix':
                z[-1]['log']['16']['prefix']=w['sha']
            elif which=='source':
                w['y'][-1][2]*=-1
            else:
                w['prices']['32']['actions']-=1
            with self.assertRaises(ValueError):
                grade(w,goal,z)

    def test_reduction(self):
        from .service import encode,CAPS
        for b in ('tour','isolate','resolve','rival','uniform'):
            for (_,k),t in read('tapes-'+b).items():
                if k not in ('Optimal','Suffix'):
                    continue
                state={}
                for n in CAPS:
                    a,d=aligned(t['x'][:n],t['y'][:n])
                    h=extend(a,d,state)
                    old=infer(a,d)
                    self.assertEqual(set(old),set(h))
                    for law,v in h.items():
                        self.assertTrue((v['fixed']==old[law]['fixed']).all())
                    self.assertEqual(complete(h),complete(old))
                    state=dict(n=n,modes=encode(h))
