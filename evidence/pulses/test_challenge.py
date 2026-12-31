import json
import unittest
from random import Random

import numpy as np
if __package__:
    from . import star as c
    from .challenge_synthetic import fixture,raw
else:
    import star as c
    from challenge_synthetic import fixture,raw


class PowerTests(unittest.TestCase):
    def test_algebra(self):
        for k in c.KINDS:
            x=c.OPEN+[c.contrast(k,1),c.contrast(k,1,2),c.self_power(k,1)]
            a=c.bank(x,k)
            self.assertTrue(np.array_equal(a[:4],c.bank(c.ALTERNATE,k)))
            for h,j,q in [(8,-32,20),(9,12,-26),(32,-32,24),(23,-15,-16)]:
                w=[h,j,q]+[8]*13
                f=[37,2] if k=='Follow' else [10,37]
                wanted=[0,h*h,f[0]*h*h,f[1]*h*h,h*h+9*(h+j)**2,
                        h*h+6*(h+j)**2+3*(h+q)**2,37*j*j]
                self.assertEqual([raw(k,w,t)*1024 for t in x],wanted)
                got=c.readings(a,np.array([w,[-u for u in w]]))*1024
                np.testing.assert_array_equal(got,[wanted,wanted])

    def test_track_moments(self):
        for k in c.KINDS:
            expected=np.zeros(4)
            for n in range(12,17):
                # Enumerate all binary track histories, holding the first
                # track at zero by exchange symmetry.
                N=2**(n-1)
                tracks=np.arange(N)[:,None]>>np.arange(n)[::-1]&1
                previous=np.full((N,2),-1)
                child=np.zeros((N,n+1),int)
                rows=np.arange(N)
                for j,col in enumerate(tracks.T):
                    p=previous[rows,col^(k=='Bridge')]
                    child[rows,p]+=1
                    previous[rows,col]=j
                m=child[:,:-1].sum(1)
                sq=((1+child[:,:-1])**2).sum(1)
                expected+=np.mean([n+m,(n+m)**2,sq,m],axis=1)/5
            np.testing.assert_allclose(c.factors(k),expected,rtol=1.e-14,atol=1.e-14)

    def test_static(self):
        for shift in range(16):
            w=np.roll([8]*8+[24]*8,-shift).tolist()
            kind='Rotate' if shift else 'Plain'
            sign=-1 if shift%2 else 1
            data=c.probe(lambda word:sign*(38+.97*raw(kind,w,word)))
            for n in (16,32):
                mode,got,work=c.fit(data['x'][:n],data['y'][:n])
                self.assertEqual((mode,got),(kind,w))
                self.assertEqual(work['actions'],12*n-19)

    def test_collision(self):
        # Conditioning on any path where the buyer selects the right
        # family, only thirteen of the fifteen leaves get self power.
        for k in c.KINDS:
            original=[9]+[-8]*15
            data=c.probe(lambda w:40+raw(k,original,w))
            self.assertEqual(data['work']['selected_family'],k)
            skip=set(range(1,16))-{w[0] for w in data['x'][19:]}
            self.assertEqual(len(skip),2)
            for i in skip:
                alternate=original.copy()
                alternate[i]=-10
                self.assertEqual(data['y'],[40+raw(k,alternate,w) for w in data['x']])
                future=[i,(48 if k=='Bridge' else 16)+i]*8
                self.assertGreater(abs(raw(k,original,future)-raw(k,alternate,future)),1.5)
            self.assertEqual([t['word'] for t in data['events']],data['x'])
            self.assertEqual([t['prior'] for t in data['events']],list(range(32)))
            self.assertEqual(data['work']['actions'],365)
            json.dumps(data,allow_nan=False)

    def test_coverage(self):
        for k in c.KINDS:
            w=[(-1)**j*(j+11) for j in range(16)]
            x=c.ALTERNATE+[[0]*10]+[c.contrast(k,i) for i in range(1,12)]
            y=[-41-raw(k,w,t) for t in x]
            mode,v,work=c.fit(x,y)
            self.assertEqual(mode,k)
            self.assertEqual(len(v),16)
            self.assertTrue(all(type(q) is int and abs(q)<=32 for q in v))
            self.assertEqual(work['generated'],work['unique_projections']+
                             work['judged_repeats']+work['start_duplicates'])
            json.dumps(work,allow_nan=False)

    def test_noisy_fits(self):
        for k in c.KINDS:
            report=fixture(6218151,k,32,128)
            self.assertTrue(report['32']['identified'])
            self.assertEqual(report['32']['hits'],128)


if __name__=='__main__':
    unittest.main()
