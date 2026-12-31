"""Independent synthetic editor, finite-query and likelihood checks."""
from fractions import Fraction
from itertools import product
import json
from random import Random
import unittest

import numpy as np

if __package__:
    from . import pooled as s
    from . import shape,pressure_bound
else:
    import pooled as s
    import shape,pressure_bound


def response(model,w,negative=0):
    law,rule=model
    state=[0]*4
    incoming=[-1]*4
    partitions=[{i} for i in range(4)]
    for op in w[:-1]:
        i=op[0]
        if len(op)==2:
            for j in range(4):
                if j in partitions[i] or incoming[j]==i:
                    state[j]=op[1]
            incoming[i]=-1
        elif law!='Clear':
            _,j,x=op
            on=any(x>>a&x>>b&1 and not x>>c&1 for a,b,c in rule)
            state[i]=state[j]
            incoming[i]=j if on and law=='Subscribe' else -1
            partitions[i].remove(i)
            partitions[i]=partitions[j] if on and law=='Share' else set()
            partitions[i].add(i)
    return state[w[-1][0]]^negative


class TestForms(unittest.TestCase):
    def test_every_witness(self):
        reference=[[i,i+1,i+2] for i in range(0,12,3)]
        self.assertEqual(len(s.FORMS),89)
        for j,((keep,clear,m,subscribe,share),_) in enumerate(s.FORMS):
            for c in range(1<<m):
                x=[3*((c>>k)&1) for k in range(m)]
                w=s.symbol(j,x)
                s.form(w)
                for law,answer in zip(s.MODES,(keep,clear,subscribe>>c&1,share>>c&1)):
                    self.assertEqual(response((law,reference),w),answer)

    def test_enumeration(self):
        data=json.loads(s.Path(s.__file__).with_name('shapes.json').read_bytes())
        self.assertEqual(json.loads(json.dumps(shape.report())),data)
        sizes=[]
        for (_,_,m,a,b),_ in s.FORMS:
            def used(v):
                return sum(any((v>>j^v>>(j^(1<<t)))&1 for j in range(1<<m)) for t in range(m))
            sizes.append((used(a),used(b)))
        self.assertEqual(tuple(map(max,zip(*sizes))),(2,4))

    def test_membership(self):
        p=s.Posterior()
        for w,y in zip(s.FIRST,[0,1]):
            p.update(s.form(w),y)
        self.assertEqual(p.ordermass,[factor*226*s.N for factor in (2,1,1,1)])
        w=[[1,0,3],[0,1],[1]]
        p.update(s.form(w),0)
        count=s.N*4//66
        for i in (0,1):
            self.assertEqual(p.freq[i,:2].tolist(),[s.N-count,count])
            self.assertEqual(int(p.errors[i].sum()),count)
            self.assertTrue((p.errors[i,p.bank[i,-count:]]==1).all())
        self.assertEqual(s.form([[1,0,1]]*5+[[0]]),[0]*9)

    def test_covariances(self):
        r=Random(301177)
        rng=np.random.default_rng(20577)
        worlds=np.ones((64,6),dtype='u4')
        worlds[:,0]=rng.integers(4,size=64)
        worlds[:,1]=rng.integers(2,size=64)
        worlds[:,2:]=s.rules()[rng.integers(s.N,size=64)]
        worlds[::2,5]=1
        q=np.zeros((len(s.FORMS),9),dtype='u4')
        words=[]
        for j,(template,_) in enumerate(s.FORMS):
            values=[r.randrange(4096) for _ in range(4)]
            words.append(s.symbol(j,values))
            q[j,:5]=template
            q[j,5:]=values
        ref=np.array([[response(s.unpack(m),w,int(m[1])) for w in words] for m in worlds])
        np.testing.assert_array_equal(ref,s.displayed(worlds,s.packed(words)))
        obs=s.displayed(worlds,s.simulated(155511,35))
        activity=ref-ref.mean(axis=0)
        expected=((activity.T@obs/len(worlds))**2).mean(axis=1)
        stats=np.empty((len(q),2),dtype='f8')
        code=s.lib().pooled_values(64,worlds.ctypes.data,len(q),q.ctypes.data,len(obs[0]),
                                   obs.ctypes.data,stats.ctypes.data)
        self.assertEqual(code,0)
        np.testing.assert_allclose(stats[:,0],ref.mean(axis=0),atol=1e-12)
        np.testing.assert_allclose(stats[:,1],expected,atol=1e-12)

    def test_feedback_shell(self):
        self.assertEqual(pressure_bound.shell(0,81,8),Fraction(8,81))
        self.assertEqual(pressure_bound.shell(9,31,31),1)
        self.assertEqual(pressure_bound.shell(14,s.N),Fraction(15**14,s.N*8**14))

    def test_replay(self):
        rule=[[0,3,6],[1,4,8],[2,5,9],[7,10,11]]
        meter=Random(3684387)
        def ask(w):
            return response(('Share',rule),w,1)^int(meter.random()<.0625)
        data=s.probe(ask)
        x,y=data['x'],data['y']
        self.assertEqual(x[:2],s.FIRST)
        self.assertEqual(len(x),32)
        for n in (16,32):
            model,bill=s.fit(x[:n],y[:n])
            self.assertEqual(model,data['choices'][str(n)])
            self.assertEqual(bill['posterior_mass'],data['events'][n-1]['mode_mass'])
            self.assertEqual(int(2*sum(response(model,w)!=z for w,z in zip(x[:n],y[:n]))>n),
                             bill['reverse'])
        json.dumps(data)


if __name__=='__main__':
    unittest.main()
