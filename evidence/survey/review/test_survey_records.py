"""Reliability checks for purchase and release readback, using synthetic data."""
import unittest
from itertools import product
import numpy as np
if __package__:
    from . import survey_math as a
    from . import read_survey as u
    from . import read_deploy as d
    from . import read_fields as f
    from . import read_frontier as e
else:
    import survey_math as a
    import read_survey as u
    import read_deploy as d
    import read_fields as f
    import read_frontier as e


class Records(unittest.TestCase):
    def test_complete_small(self):
        x=[[0]+[0,0,2,2]*3,[2]+[2,2,0,0]*3]
        for k in ('lag','run'):
            signatures={}
            for z in product((0,1),repeat=3):
                obs=a.predict(dict(kind=k,field=list(z)+[0]*573),x)
                signatures.setdefault(obs.tobytes(),[]).append(z)
            for raw,fields in signatures.items():
                trace=np.frombuffer(raw,dtype=np.int64).reshape(2,12)
                state=u.components(x,trace,k)
                self.assertEqual(state[0],dict(visits=3,sizes=[3],free=573))
                self.assertEqual(len(fields),2)
                self.assertIn(tuple((state[1][:3]>0).astype(int)),fields)
                for j in range(24):
                    bad=trace.copy()
                    bad.flat[j]=3-bad.flat[j]
                    self.assertEqual(u.components(x,bad,k) is not None,bad.tobytes() in signatures)

    def test_commitments(self):
        # Fabricate Flat recordings and re-sign after corruptions.
        def unit(which):
            x=a.OPENING+u.FIXED['scatter']
            y=[[1]*12 for _ in range(32)]
            if which=='price':
                y[10][1]=2
            if which=='choice':
                x[3]=x[2]
            log=[dict(before=a.sha([x[:i],y[:i],w,{}]),work={}) for i,w in enumerate(x)]
            if which=='receipt':
                log[28]['before']=log[25]['before']
            data=dict(x=x,y=y,log=log,prices={str(n):a.fees(n) for n in (16,32)},sha=a.sha([x,y]))
            if which=='actions':
                data['prices']['16']['actions']=230
            billing=dict(kib=64,cpu=.01,wall=.01)
            r=dict(g=818299,k='Flat',sha=data['sha'],actions=0,cost=billing,replay=a.sha(data))
            t=dict(g=818299,k='Flat',cost=billing,**data)
            u.bought('scatter',t,r)
        unit(None)
        for q in ['price','choice','receipt','actions']:
            with self.subTest(path=q),self.assertRaises(ValueError):
                unit(q)

    def test_models(self):
        x=a.OPENING+[[0]+12*[0]]
        y=np.ones((3,12),int)
        self.assertEqual(len(u.compact(x,y)),4)
        self.assertEqual(len(u.laws(x,y)),2)
        self.assertEqual(f.PATTERNS.shape,(108,576))
        self.assertTrue(np.allclose(f.PRIOR.diagonal(),1.))
        self.assertGreater(np.linalg.eigvalsh(f.PRIOR).min(),0.)
        estimates=[0,12,0,0,0]
        for k in ('lag','run'):
            estimates.extend([int(np.count_nonzero(a.predict(dict(kind=k,field=v.tolist()),x)!=y))
                              for v in f.PATTERNS])
        declared=dict(loss=estimates,pick=0)
        self.assertEqual(f.library(x,y,declared,dict(kind='flat')),221)
        with self.assertRaises(ValueError):
            f.library(x,y,dict(declared,pick=2),dict(kind='key',direction=1))

    def test_billing(self):
        spec=dict(kind='flat')
        b=a.encode(spec)
        fee=dict(kib=9,cpu=2.5,wall=4.)
        row=dict(spec=spec,sha=a.sha(b),raw=b.decode(),nodes=2,cells=0,units=2,emission=fee,
                 fit=fee,cost=dict(kib=9,cpu=5.,wall=8.))
        self.assertTrue(d.verify_payload(row,'sample'))
        row['cost']['cpu']+=1
        with self.assertRaises(ValueError):
            d.verify_payload(row,'sample')
        row['cost']['cpu']=5.
        self.assertFalse(d.verify_payload(dict(row,fit=dict(fee,cpu=3.),
                         cost=dict(row['cost'],cpu=5.5)),'sample'))
        tr=np.ones((16,12),int)
        target=-np.ones((128,24),int)
        out=d.metric(tr,-target,-tr,target,False)
        self.assertEqual((out['head'],out['hits'],out['paid_wrong']),(-1,0,0))

    def test_cycle(self):
        forward,reverse=e.cycle()
        self.assertEqual(len(forward),48)
        paths=a.OPENING+forward
        m=dict(kind='key',direction=3)
        options=e.options(paths,a.predict(m,paths))
        extra=e.distinguishing(options)
        self.assertGreater(len(options),1)
        for more in ([extra],reverse):
            x=paths+more
            self.assertEqual(e.options(x,a.predict(m,x)),[m])


if __name__=='__main__':
    unittest.main()
