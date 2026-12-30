"""Tests independent of development draws and of the native assignment solver."""
import itertools
import json
import math
import unittest

import numpy as np
if __package__:
    from . import sampling as s
    from .sampling_smoke import generate
else:
    import sampling as s
    from sampling_smoke import generate


def likelihood(spec,row):
    law,p,q = spec
    h,x,y,b = row.tolist()
    linked,noise = 1.,1.
    for j,v in enumerate(b):
        a=x[p[j]]
        if law=='range':
            a=abs(a-y[q[j]])
        if law=='peak':
            a=max(a,h[q[j]])
        counts=(4,4,4,4) if law=='direct' else ((4,6,4,2) if law=='range' else (1,3,5,7))
        base=counts[v]/16
        noise *= base
        linked *= .4*base+.6*(a==v)
    return linked,noise


class Sampling(unittest.TestCase):
    def test_distinct_conditioning(self):
        p=list(range(9))
        support=[[('peak',p,p[::-1]),.4],[('range',p,p),.35],[('direct',p,[]),.25]]
        x=np.random.default_rng(9477017).integers(0,4,(35,4,9))
        want,trans=[],[]
        for row in x:
            a,b,pr=0.,0.,0.
            for spec,w in support:
                joint,null=likelihood(spec,row)
                a+=joint*w
                b+=null*w
                pr+=w*joint/(joint+null)
            want.append(a/(a+b))
            trans.append(pr)
        self.assertGreater(np.max(np.abs(np.subtract(want,trans))),.005)
        np.testing.assert_allclose(s.predict(dict(support=support),x),want,rtol=1e-13)
        np.testing.assert_allclose(s._mix(support,x,pool=True)[0],trans,rtol=1e-13)

    def test_coarsened_permutation_partition(self):
        # The eight nonzero output slots see only impossible symbols on
        # informative rows. One slot remains, so 81 pairs suffice to sum
        # the prior exactly. All unlabeled rows are invariant to wiring.
        rng=np.random.default_rng(9400654)
        x=np.zeros((48,4,9),int)
        x[1]=3
        x[2:16]=rng.integers(2,size=(14,4,9))
        x[2:16,3,1:]=3
        paid=[(i,int(i!=1 and i<12)) for i in range(16)]
        _,data,work=s.estimate(x,paid)
        expected={}
        for law in s.LAWS:
            def first(j):
                return [j]+[i for i in range(9) if i!=j]
            values=[]
            for i,j in itertools.product(range(9), repeat=2):
                spec=law,first(i),first(j) if law!='direct' else []
                score=0.
                for t,r in enumerate(x[2:],2):
                    linked,null=likelihood(spec,r)
                    score+=math.log((linked+null)/2 if t>=16 else (linked if t<12 else null))
                values.append(score)
            expected[law]=float(np.logaddexp.reduce(values)-math.log(81))
            if law=='direct':
                expected['installed']=values[0]
        weights=[]
        for key,law in zip(work['parts'],('installed','direct','range','range','peak','peak')):
            self.assertAlmostEqual(work['parts'][key]['log_evidence'],expected[law],places=9)
            if key not in ('range1','peak1'):
                weights.append(expected[law]+(math.log(2) if key=='installed' else 0))
        mass=np.exp(np.subtract(weights,max(weights)))
        self.assertAlmostEqual(work['identity_mass'],float(mass[0]/sum(mass)),places=11)
        self.assertAlmostEqual(sum(w for _,w in data['support']),1.,places=11)

    def test_projection_and_code(self):
        x,paid,test,_,_=generate(9402998,'peak')
        spec,data,work=s.estimate(x,paid[:16])
        alt,other,_=s.estimate(x,[(i,1-v) for i,v in paid[:16]])
        self.assertEqual((spec,data),(alt,other))
        self.assertTrue(all(v is None for v in data['pool'][:16]))
        self.assertTrue(all(0<=v<=1 for v in data['pool'][16:]))
        support=data['support']
        self.assertEqual(sum(d['direct_states'] for d in work['parts'].values()),math.factorial(9))
        proxy=s._draw_proxy(support)
        p=s.predict(data,proxy)
        scores=[]
        for candidate,w in support:
            yes=s.predict(dict(support=[[candidate,1.]]),proxy)>=.5
            scores.append(np.mean(np.where(yes,p,1-p)))
        self.assertEqual(work['selected'],int(np.argmax(scores)))
        self.assertEqual(tuple(support[work['selected']][0]),spec)
        self.assertTrue(np.array_equal(s.predict(data,test),s.predict(json.loads(json.dumps(data)),test)))
        json.dumps([spec,data,work],allow_nan=False)

    def test_bad(self):
        a,paid,*_=generate(9402015,'direct')
        with self.assertRaises(ValueError):
            s.estimate(a,paid+[paid[0]])
        with self.assertRaises(ValueError):
            s.estimate(a,paid[:15]+[paid[3]])
        with self.assertRaises(ValueError):
            s.estimate(a,-np.array(paid[:2]))
        with self.assertRaises(ValueError):
            s.estimate(a.astype(float),paid)


if __name__=='__main__':
    unittest.main()
