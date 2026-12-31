"""Independent reader exercises. Only generated fixtures are used here."""
from collections import Counter
import json
import unittest
import numpy as np
if __package__:
    from . import monitor_math as a,check_pool as p,grade_check as g
else:
    import monitor_math as a,check_pool as p,grade_check as g


def wrap(v):
    obj=a.expected(v)
    b=a.canon(obj)
    nodes=obj['nodes']
    return dict(raw=b.decode(),spec=v,sha=a.sha(b),cells=len(obj['initial']),
        nodes=len(nodes),units=len(nodes)+sum(len(k[2]) for k in nodes if k[0]=='gather'))


class Monitor(unittest.TestCase):
    def test_transition(self):
        for i in range(5):
            v=a.design(i,[4,-4,0,-1,3,-2,1,2])
            m=a.vm(wrap(v))
            for j in range(36):
                z=a.trace(m,[[j],[j]])
                self.assertEqual(z[0],z[1])
            e=wrap(v)
            # Even a self-consistent replacement digest cannot change the law.
            obj=json.loads(e['raw'])
            obj['nodes'][1][2][7]+=1
            e['raw']=a.canon(obj).decode()
            e['sha']=a.sha(e['raw'].encode())
            with self.assertRaises(ValueError):
                a.vm(e)
        self.assertEqual(a.trace(m,[[35,35],[33,35],[33,34]]).tolist(),[[0,0],[26,25],[26,0]])

    def test_factorization(self):
        obs=np.asarray([[0,0,0,0,1,0,1,1],[1,1,1,0,1,0,0,0]])
        x=[[1,33,2,2,1,32,3,2],[33,13,15,15,14,12,33,12]]
        for i in range(5):
            fs=p.factors(x,obs,i,integer=True)
            for q in (0,1,12345,65535):
                spec=p.as_spec(i,q)
                terms=p.raw_numerators(spec,x,obs)
                dig=[a.G.index(t) for t in spec['gains']]
                self.assertEqual(terms,fs[np.arange(8),dig].prod(0).tolist())
        x[0][1]=24
        with self.assertRaises(ValueError):
            p.factors(x,obs,2)
        p.factors(x,obs,0)

    def test_precommit(self):
        x=g.OPEN.copy()
        t=dict(x=x,y=[[0]*8,[1]*8],orders=[])
        for i in range(2):
            detail=dict(forecast=[.5]*8)
            t['orders'].append(dict(detail=detail,answer=a.sha(t['y'][i]),seal=a.sha([i,x[i],detail])))
        g.strategy(t,'uniform',Counter())
        t['orders'][0]['detail']['forecast'][3]=.6
        with self.assertRaises(ValueError):
            g.strategy(t,'uniform',Counter())

    def test_isolated_head(self):
        z=np.zeros((2,8),dtype=int)
        bits=[[1]*8,[0]*8]
        (v,s,d),wt,ll=a.exact_head(z,bits)
        self.assertEqual(2*v,1600*d)
        self.assertEqual(s,0)
        self.assertAlmostEqual(sum(wt),1)
        with self.assertRaises(ValueError):
            a.calibration(z,bits,dict(head=[.5,.01],weights=wt,ll=ll))

    def test_boundaries(self):
        fee=dict(cpu=5,kib=524288,wall=8.)
        self.assertTrue(a.cost(fee,5))
        self.assertFalse(a.cost({**fee,'cpu':5.01},5))
        self.assertFalse(a.cost({**fee,'kib':524289},5))


if __name__=='__main__':
    unittest.main()
