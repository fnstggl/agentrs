"""Invented histories and independent direct arithmetic for the challenger."""
import json
from itertools import product
from resource import getrusage, RUSAGE_SELF
from time import process_time
import unittest

import numpy as np
if __package__:
    from . import challenge as c
else:
    import challenge as c


LOG={}
# Index 0 is the least significant mount.
STATES=list(product((0,1),repeat=4))
ROUTE=(0,2,3,1)


def allowed(code):
    # One assignment bit set per legal way to satisfy a token. Padding is 88.
    v=np.zeros(89,np.uint16)
    shift=bool(code>>20)
    for t in range(88):
        if t<8:
            a,b=divmod(t,2)
            i=ROUTE[a] if shift and b else a
            subset=[s[i]==b for s in STATES]
        else:
            k,p=divmod(t-8,16)
            i,j=divmod(p,4)
            subset=[code>>(4*k+2*s[i]+s[j])&1 for s in STATES]
        v[t]=sum(int(b)<<a for a,b in enumerate(subset))
    v[88]=65535
    return v


def upack(words):
    words=np.asarray(words)
    return np.where(np.arange(words.shape[1]-1)<words[:,0,None],words[:,1:],88)


def prior(a):
    z=np.full((len(a),len(c.ID)),65535,dtype=np.uint16)
    for column in a.T:z&=PERMISSION[column]
    return z!=0


PERMISSION=np.column_stack([allowed(i) for i in c.ID.tolist()])
PAIR=np.array([[1-a,1-b] if sign else [a,b] for sign in (0,1)
               for a in (.05,.15,.25) for b in (.95,.85,.75)])


def bayes(z,y):
    # Explicit independent likelihood per reply. The fair sign on the first
    # support is the union of Plain and Reverse with equal prior masses.
    likelihood=np.ones((z.shape[1],len(PAIR)))
    for flags,bit in zip(z,y):
        p=np.where(flags[:,None],PAIR[:,1],PAIR[:,0])
        likelihood*=p if bit else 1-p
    odds=np.array([2.,1.]+[1/32]*32+[1/1024]*1024)
    likelihood*=odds[:,None]
    return likelihood/likelihood.sum()


def predict(z,q):
    return float((q@PAIR[:,0]).sum())+z@(q@(PAIR[:,1]-PAIR[:,0]))


def estimate(z,y):
    weight=np.ones(18)
    for k,b in zip(z,y):
        p=PAIR[:,int(k)]
        weight*=p if b else 1-p
    return weight@PAIR/weight.sum()


def fixture():
    words=[[],[0,1],[2,3],[3,4],[7,2],[7,6],
           [0,3,9,10,14,47],[1,2,9,12],[4,19,20],[9,14,16],
           [3,16,49,43],[19,12,17,9,14,83],[3,0,16,51],[0,2,41,73],
           [5,4,9,10],[0,3,9,9,28]]
    x=words+[list(reversed(w)) for w in words]
    y=[1,0,0,1,0,1,1,1,1,0,0,1,0,1,1,1,1,1,0,1,0,1,0,0,1,0,1,1,0,1,1,0]
    return x,y


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t=process_time()
        LOG['setup']=c.setup()
        LOG['setup_cpu']=process_time()-t
        cls.state=c._state()
        cls.integration=upack(c._integration())

    def test_posterior(self):
        x,y=fixture()
        z=prior(upack(c._pack(x)))
        self.assertTrue(np.array_equal(z,c._clean(self.state['lib'],c._pack(x))))
        for n in (0,1,2,8,16,32):
            _,q,_,_=c._posterior(x[:n],y[:n])
            np.testing.assert_allclose(q,bayes(z[:n],y[:n]),atol=1.e-14,rtol=1.e-11)
        for bad in [[-1],[8],[13],[23],[88],[True],[3]*7]:
            with self.assertRaises(ValueError):c._pack([bad])

    def test_polynomial(self):
        # All local truth tables on three parts, including empty, repeated
        # and contradictory constraints, checked on both clamp routes.
        words=[[],[0,1],[2,3],[3,4],[1,3,9,14,32],[9,9,9,9],
               [9,31,44,28],[19,12,17,9,14,35],[0,2,9,28,43],[4,7,25,25,10]]
        n=len(words)
        w=c._pack(words)
        terms=np.empty(1<<19,np.uint32)
        offsets=np.empty(4*n,np.int32)
        freq=np.empty(2*c.D)
        stats=np.zeros(4,np.int64)
        count=self.state['lib'].joint_expand(n,w.ctypes.data,len(terms),terms.ctypes.data,
                    offsets.ctypes.data,freq.ctypes.data,stats.ctypes.data)
        self.assertGreater(count,0)
        ids=np.arange(4096)
        for shift in range(2):
            expected=np.zeros(len(ids))
            for j,word in enumerate(words):
                actual=np.zeros(len(ids),int)
                start,length=offsets[2*(shift*n+j):2*(shift*n+j)+2]
                for a in terms[start:start+length]:
                    mask=int(a)&(c.D-1)
                    actual[(ids&mask)==mask]+=(int(a)>>20)-2048
                direct=np.zeros(len(ids),bool)
                for config in STATES:
                    valid=np.ones(len(ids),bool)
                    for t in word:
                        if t<8:
                            i,b=divmod(t,2)
                            valid&=config[ROUTE[i] if shift and b else i]==b
                        else:
                            part,p=divmod(t-8,16)
                            i,k=divmod(p,4)
                            valid&=(ids>>(4*part+2*config[i]+config[k])&1)>0
                    direct|=valid
                np.testing.assert_array_equal(actual,direct)
                expected+=direct
            np.testing.assert_array_equal(expected,freq[shift*c.D+ids])
        LOG['polynomial_checks']=2*n*len(ids)

    def test_global_scores(self):
        x,y=fixture()
        tests=0
        rng=np.random.default_rng(814631)
        ids=[0,15,c.D-1,c.D,2*c.D-1]+rng.integers(2*c.D,size=13).tolist()
        for n in (16,32):
            paid=upack(c._pack(x[:n]))
            best,bill,scores,traces,target=c._score(x[:n],y[:n])
            self.assertLessEqual(scores[best],scores.min()+1.01e-12)
            q=bayes(prior(paid),y[:n])
            fresh=prior(self.integration[::73])
            np.testing.assert_allclose(target[::73],predict(fresh,q),atol=1.e-12,rtol=0)
            risk=bill['real_loss']
            for i in ids+[best,bill['prior']['id']]:
                permit=allowed(i)
                z=np.bitwise_and.reduce(permit[paid],axis=1)!=0
                self.assertEqual(sum(int(t)<<j for j,t in enumerate(z)),int(traces[i]))
                head=estimate(z,y[:n])
                a=np.bitwise_and.reduce(permit[self.integration],axis=1)!=0
                self.assertEqual(int(a.sum()),self.state['freq'][i])
                loss=risk+np.square(target-head[a.astype(int)]).mean()
                self.assertAlmostEqual(float(scores[i]),float(loss),places=10)
                tests+=1
        LOG['direct_global_scores']=tests

    def test_acquisition(self):
        x,y=fixture()
        x=x[:9]
        y=y[:9]
        q=bayes(prior(upack(c._pack(x))),y)
        data=c.acquisition(x,y)
        A=prior(upack(c._pack(c.menu())))
        np.testing.assert_array_equal(A,self.state['z'])
        p=predict(A,q)
        np.testing.assert_allclose(p,data['p'],atol=1.e-13,rtol=0)
        # Direct predictive covariance without spectral decomposition.
        lo,hi=PAIR.T
        dm=hi-lo
        proposal=A*(q@(dm*dm))+(q@(lo*dm))-p[:,None]*(q@dm)
        zero=float((q@(lo*lo)).sum())+A@(q@(lo*dm))-p*float((q@lo).sum())
        gram=self.state['K']
        centered=zero+proposal@(self.state['freq'][c.ID]/c.G)
        gain=(centered**2+np.einsum('ij,ij->i',proposal@gram,proposal))/(p*(1-p))
        self.assertTrue(np.all(gain>=data['lower']-1.e-12))
        self.assertTrue(np.all(gain<=data['upper']+1.e-12))
        np.testing.assert_allclose(gain[data['short']],data['fine'],atol=1.e-12,rtol=0)
        j=data['chosen']
        self.assertLessEqual(float(gain.max()-gain[j]),data['bill']['gap']+1.e-12)
        # Re-evaluate the winning question by hypothetical reply-conditioned
        # means on every synthetic design, directly from the packed truth.
        answers=np.where(A[j,:,None],hi,lo)
        yes=q*answers/p[j]
        no=q*(1-answers)/(1-p[j])
        mse=0.
        for row in range(0,c.G,3072):
            F=np.unpackbits(self.state['clean'][row:row+3072],axis=1,bitorder='little')[:,:c.N]
            diff=predict(F,yes)-predict(F,no)
            mse+=float(diff@diff)
        self.assertAlmostEqual(mse*p[j]*(1-p[j])/c.G,gain[j],places=11)
        LOG['direct_acquisition']=dict(choices=len(gain),id=j,
                         regret=float(gain.max()-gain[j]),bound=data['bill']['gap'])

    def test_trace(self):
        # An invented install with a fixed sparse perturbation, no host.
        buyer=c.Buyer()
        x=[]
        y=[]
        elapsed=0.
        charges=0
        max_gap=0.
        for i in range(32):
            t=process_time()
            w,bill=buyer.choose(x,y)
            elapsed+=process_time()-t
            if i in (0,1,9,17,31):
                self.assertEqual((w,bill),c.Buyer().choose(x,y))
            if i<2:self.assertEqual(w,c.OPEN[i])
            self.assertGreater(bill['p'],0.)
            self.assertLess(bill['p'],1.)
            self.assertLessEqual(len(w),6)
            charges+=bill['evaluated']
            max_gap=max(max_gap,bill.get('gap',0.))
            x.append(w)
            clean=prior(upack(c._pack([w])))[0,219]
            y.append(int(clean)^(i%11==8))
        self.assertEqual(charges,2+30*c.MENU)
        actions=64+sum(map(len,x))
        self.assertLessEqual(actions,256)
        LOG['buyer']=dict(cpu=elapsed,forecasts=charges,actions=actions,
                          largest_gap=max_gap,probe_tape=x,replies=y)
        for n in (16,32):
            t=process_time()
            z=c.fit(x[:n],y[:n])
            cost=process_time()-t
            self.assertEqual(z,c.fit(x[:n],y[:n]))
            LOG[str(n)]=dict(cpu=cost,fit=z)


if __name__=='__main__':
    suite=unittest.main(exit=False)
    if not suite.result.wasSuccessful():raise SystemExit(1)
    LOG.update(tests=suite.result.testsRun,peak_kib=getrusage(RUSAGE_SELF).ru_maxrss)
    print(json.dumps(LOG,indent=2))
