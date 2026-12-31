"""Synthetic checks of candidate energies, anchors, release order and counters."""
import unittest
import itertools
import numpy as np
if __package__:
    from .read_world import fields,signal,world
    from .read_rival import order,counts,metering
    from .read_active import predict,penalty,menus
    from .read_probe import generate,readings,sensors,PROJ,ROWS,CONTEXT
else:
    from read_world import fields,signal,world
    from read_rival import order,counts,metering
    from read_active import predict,penalty,menus
    from read_probe import generate,readings,sensors,PROJ,ROWS,CONTEXT


class CheckChoices(unittest.TestCase):
    def test_prediction(self):
        x=np.asarray(menus()[0])
        bank=[world(491,k)[0]for k in ['Still','Bind','Frame','Clutch']]
        for v,s in zip(predict(bank,x),bank):
            np.testing.assert_array_equal(v,signal(s,x)[0])
        self.assertEqual(penalty(np.asarray([1,-1,1,-1]),np.array([1,-1,1,-1])),0)
        self.assertAlmostEqual(penalty(np.zeros(3,dtype=int),np.ones(3)),.75)
        self.assertAlmostEqual(penalty(np.array([-1,1]),np.array([2,-2])),2*.9**2)

    def test_roots(self):
        spec=world(184,'Clutch')[0]
        p,f,c=fields(spec)
        roots=(1,2)
        x=[[9,27,18,0,12,30,31,26]]
        q,z=readings(generate(p,roots),roots,x)
        self.assertEqual(q.tolist(),[3])
        h=list(map(tuple,CONTEXT)).index((3,f[1],c[1],f[2],c[2]))
        i=list(map(tuple,ROWS)).index((p[3],f[3],c[3]))
        np.testing.assert_array_equal(z[:,h,i],signal(spec,x)[0])
        with self.assertRaises(ValueError):
            readings(generate(p,roots),roots,[[9,27,36,0,12,30,31,26]])
        paths=np.array([[[0,0],[0,0]],[[0,1],[0,0]]])
        j,v,g=sensors(paths,np.ones(2))
        self.assertEqual(j,1)
        self.assertLess(g,.1)
        self.assertNotEqual(PROJ[0,v[1]],PROJ[1,v[1]])

    def test_order_and_bill(self):
        x=[[18,0,1,9,0,27,0,8],[28,11,3,18,4,27,0,8]]
        def value(p):
            total=0
            for prefix in range(1,4):
                for word in x:
                    seen=set()
                    for z in word:
                        key,sensor=divmod(z,9)
                        if key:
                            if key not in p[:prefix]:
                                break
                            seen.clear()
                        total+=1 if sensor in seen else 3
                        seen.add(sensor)
            return total
        self.assertEqual(value(order(x)),max(map(value,itertools.permutations([1,2,3]))))
        kept,drop,free=counts(1,True)
        w=dict(full_ticks=32,collapsed=free,expansions=165,pruned=0,bounded=0,subset_arcs=1,
               expansion_ticks=1320,kept=kept.tolist(),dropped=drop.tolist(),
               projection_ticks=672*193,projection_candidates=193)
        metering(w,2,1,True)
        for k in ('full_ticks','collapsed','expansions','pruned','bounded','subset_arcs','projection_ticks'):
            with self.assertRaises(ValueError):
                metering({**w,k:w[k]+1},2,1,True)


if __name__=='__main__':
    unittest.main()
