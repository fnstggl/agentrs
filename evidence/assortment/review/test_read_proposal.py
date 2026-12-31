"""Compare the reviewer with independent scalar arithmetic on miniature problems."""
import math
import unittest
import numpy as np
if __package__:
    from . import read_proposal as r
else:
    import read_proposal as r


class Proposal(unittest.TestCase):
    def test_mass(self):
        rng=np.random.default_rng(80769243)
        table=rng.integers(8,size=(9,30))
        y=rng.multinomial(6,[.125]*8,size=9)
        live=np.arange(30)%4!=0
        theta=rng.normal(0,.08,216)
        actual,desc=r.distribution(y,table,live,theta,False)
        self.assertEqual(len(desc['forecast']),4)
        model=theta[:192].reshape(8,24)
        logits=[0.]*30
        prev=[[0.]*8 for _ in range(7)]
        for it in range(4):
            e=list(map(math.exp,logits))
            p=[a/sum(e) for a in e]
            z=[[sum(p[k] for k,u in enumerate(row) if u==item) for item in range(8)]
               for row in table[2:]]
            if not it: initial=z
            for j in range(7):
                for item in range(8):
                    target=y[j+2,item]/6
                    pred=z[j][item]
                    diff=math.log((target+.02)/(pred+.02))
                    x=[target,pred,initial[j][item],target-pred,diff,(it+1)/4,prev[j][item],1.]
                    msg=sum(theta[192+k]*math.tanh(math.fsum(
                        x[l]*model[l,k] for l in range(8))) for k in range(24))
                    prev[j][item]=.25*diff+msg
            for k in range(30):
                logits[k]+=sum(prev[j][table[j+2,k]] for j in range(7))/math.sqrt(7)
        expected=np.array([math.exp(s) if ok else 0 for s,ok in zip(logits,live)])
        np.testing.assert_allclose(actual,expected/expected.sum(),atol=1e-13,rtol=1e-13)

    def test_replacement(self):
        rng=np.random.default_rng(7425172)
        t=rng.integers(8,size=(10,90))
        y=rng.multinomial(6,[.125]*8,size=10)
        q=rng.integers(90,size=(12,128,8))
        bank,hits,_,_=r.profile_bank(t,y,q)
        for idx in range(4):
            def total(words):
                return sum(min(y[j,item],list(row[words]).count(item))
                           for j,row in enumerate(t) for item in range(8))
            words=[]
            for i in range(12):
                s=i%6
                if len(words)==6: choices=[words.pop(s),*q[i,idx]]
                else: choices=q[i,idx]
                best=max(choices,key=lambda c:total(words+[c]))
                words.insert(s,best)
            self.assertEqual(words,bank[idx].tolist())
            self.assertEqual(total(words),hits[idx])

    def test_crossover(self):
        counts=np.array([[[6,0],[0,6],[3,3]]])
        arm=dict(counts=counts,hits=np.array([3,3,2]),estimate=counts[:,0]*512)
        other=dict(estimate=counts[:,1]*512)
        self.assertEqual(r.choose(arm,arm,'forecast')[0],0)
        self.assertEqual(r.choose(arm,other,'forecast')[0],1)
        self.assertEqual(r.choose(arm,other,'paid'),(0,None))

    def test_undercharge(self):
        u=dict(cpu=.01,kib=12,wall=.02)
        info=dict(shared=u,proposal=u,selection=u)
        trials=dict(learned={'work':info},ratio={'work':info})
        trials['cross']=dict(work=dict(info,extra=u),cost=dict(cpu=.03,wall=.09,kib=14))
        with self.assertRaises(ValueError):
            r.bindings(trials,'cross','learned','ratio')


if __name__=='__main__':
    unittest.main()
