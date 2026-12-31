"""Independent direct checks of the legal witnesses and native counters."""
import os
import unittest
import numpy as np
if __package__:
    from . import route_certificate as c, route_risk as r
else:
    import route_certificate as c, route_risk as r


def play(x,w,law,start):
    for page in x:
        start=c.visit(page,w,law,start)[-1]
    return start


class Check(unittest.TestCase):
    def test_proof(self):
        d=c.run()
        self.assertEqual(d['law']['same'],576)
        self.assertEqual(d['memory']['Return'][0][2],3)
        self.assertEqual(d['substitutions']['outputs'],[[2,2],[0,1]])
        self.assertEqual(d['first_pair']['ordered_pairs'],30)

    def test_law(self):
        words=r.evidence(np.random.default_rng(984903825),128)[0]
        for w in words:
            for k in (0,3):
                self.assertEqual(c.answer(c.armed(k),w,False),[2,3])
                if k<=w[1,0]<k+3:
                    self.assertNotEqual(c.answer(c.armed(k),w,True),[2,3])
        self.assertEqual(c.answer([c.START,((1,2,3,0),)*6],w,True),[1,2])

    def test_native(self):
        lib=r.native(os.getenv('ALT_ROUTE','alt_route.so'))
        rng=np.random.default_rng(951285)
        panel=r.evidence(rng,1)
        truth,goals,roots=[t[0] for t in panel]
        for design in r.DESIGNS:
            query=r.orders(rng,1,design)
            x,s=[t[0] for t in query]
            actual=r.scan(lib,query,panel)[0]
            for ret in (0,1):
                def tape(w):
                    return [[play(page,w,ret,(int(start)+h)%4) for h in (0,1)]
                             for page,start in zip(x,s)]
                visible=tape(truth)
                for j in range(9):
                    options=[]
                    for b in range(6):
                        if b==truth[j,0]:continue
                        w=truth.copy()
                        w[j,1]=b
                        endpoints=[play(g,w,ret,z) for g,z in zip(goals,roots)]
                        options.append((tape(w),endpoints))
                    for i,n in enumerate(r.ORDERS):
                        ok=[v for t,v in options if t[:n]==visible[:n]]
                        votes=[np.bincount(z).max() for z in zip(*ok)]
                        self.assertEqual(actual[ret,j,i].tolist(),[len(ok),*votes])
        bad=truth.copy()
        bad[0,1]=bad[0,0]
        with self.assertRaisesRegex(ValueError,'field'):
            r.scan(lib,query,(bad[None],*panel[1:]))


if __name__=='__main__':
    unittest.main()
