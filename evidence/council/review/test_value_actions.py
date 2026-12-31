"""Independent path oracle and adverse checks for pre-answer offers."""
from fractions import Fraction as Q
import unittest
import numpy as np
from council.review import pilot_source as s
if __package__:
    from . import value_action_math as m,value_action_check as r
else:
    import value_action_math as m,value_action_check as r


def literal(word,pi,duels):
    expected=[Q(0)]*8
    def descend(t,leader,prob,appeal):
        if not prob or t==9:
            return
        contender=word[t]
        base=Q(duels[contender,leader])
        if appeal and leader not in (contender,word[t-1]):
            base+=Q(duels[contender,word[t-1]])*(1-base)
        expected[t-1]+=base*prob
        descend(t+1,contender,prob*base,appeal)
        descend(t+1,leader,prob*(1-base),appeal)
    descend(1,word[0],pi,True)
    descend(1,word[0],1-pi,False)
    return [float(Q(26,300)+Q(248,300)*p) for p in expected]


class Audit(unittest.TestCase):
    def test_marginal(self):
        d=np.zeros((25,25))
        for i in range(1,25):
            d[i,0]=1
            for j in range(1,i):
                d[i,j]=((3*i+j)%7+1)/8
                d[j,i]=1-d[i,j]
        words=[*s.OPEN,[3,2,2,1,0,3,4,3,1],[2,0,1,0,2,0,1,0,2]]
        for pi in (Q(0),Q(3,8),Q(1)):
            truth=[literal(w,pi,d) for w in words]
            observed=m.marginal(d,float(pi),np.array(words))[0]
            np.testing.assert_allclose(truth,observed,rtol=0,atol=1.e-14)

    def test_blind(self):
        m1=(None,'unknown',{('blind',10000):np.ones(20)})
        q=m.decision('exposure',m1,s.OPEN,None,m.fixed()[0])[0]
        self.assertEqual(q,m.decision('exposure',m1,s.OPEN,object(),m.fixed()[0])[0])
        self.assertTrue(all(q[k] is None for k in ('mode','forecast','prior')))
        counts=np.bincount(s.flatten(s.OPEN),minlength=25)
        self.assertEqual(q['words'][1],sorted(q['words'][0],key=lambda j:-counts[j]))

    def test_first_ties(self):
        rank=np.ones(25)
        sample,ordered=m.slate(m.fixed()[1][0],np.zeros(25),rank)[:2]
        self.assertEqual(sample,ordered)
        dummy=np.zeros((6,88))
        self.assertEqual(m.choose('two',dummy,np.ones(88),None,4)[1],0)
        self.assertEqual(m.choose('zero',dummy,None,None,4)[1],4)
        self.assertEqual(m.choose('variance',None,None,np.full((6,8),.5),4)[1],0)

    def test_foreknowledge(self):
        y=[[0]*8,[1]+[0]*7]
        x=s.OPEN
        item=dict(chosen=1,words=x)
        row=dict(work=item,before=s.digest([x,y,x[1],item]))
        r.verify_event(x,y,x[1],item,row)
        self.assertRaises(ValueError,r.verify_event,x,y+[[1]*8],x[1],item,row)
        self.assertRaises(ValueError,r.verify_event,x,y,x[0],item,row)
        self.assertRaises(ValueError,r.verify_event,x,y,x[1],item,row|dict(before='0'*64))


if __name__=='__main__':
    unittest.main()
