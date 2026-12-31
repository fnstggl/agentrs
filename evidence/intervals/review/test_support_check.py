"""Independent tiny-state stress checks for the compatibility counter."""
import unittest
from itertools import product
import numpy as np
if __package__:
    from . import support_check as r
else:
    import support_check as r


def direct(g,p,h,q,feedback):
    out=[]
    for i in range(len(p)):
        if i%8==0:a=b=0
        if feedback:
            a,b=(p[i] if g[i]>b else p[i]+a),(q[i] if h[i]>a else q[i]+b)
        else:
            a=p[i] if g[i]>0 else p[i]+a
            b=q[i] if h[i]>a else q[i]+b
        out.append(a-b)
    return out


class Checks(unittest.TestCase):
    def test_counterfactual(self):
        hi=['max',0,['max',1,2]]
        lo=['min',0,['min',1,2]]
        p=['max',3,['max',4,5]]
        q=['min',3,['min',4,5]]
        a,b=[hi,p,lo,q,-1,2],[hi,p,hi,q,-1,2]
        splits=r.separate([a,b],[1,1])['paths']
        self.assertEqual(splits[-1],2)
        self.assertEqual(splits[0],1)
        with self.assertRaises(ValueError):
            r.separate([b,b],[1,1])

    def test_direct(self):
        rng=np.random.default_rng(7588302)
        for trial in range(48):
            e=rng.integers(-9,10,size=(16,9))
            e[:,0]=0
            e[:,1]=e[:,2]
            hot=r.cut_table(e)
            choices=e.T.tolist()
            p,q=rng.integers(-9,10,size=(2,16)).tolist()
            if trial%6==0:p=[0]*16
            if trial%6==1:q=[0]*16
            if trial%6==2:q=p
            if trial%6==3:q=[-v for v in p]
            answers={(f,g,h):direct(choices[g],p,choices[h],q,f)
                     for f,g,h in product((False,True),range(9),range(9))}
            d=answers[bool(trial%2),trial%9,(trial//4)%9]
            truth={t for t,v in answers.items() if v==d}
            got=set()
            for f,a,b in r.forced(p,q,d,hot):
                for i in r.members(a):
                    for j in r.members(r.seconds(choices[i],p,q,d,b,hot,f)):
                        got.add((f,i,j))
            self.assertEqual(truth,got)

    def test_folding(self):
        first=('feedback',1,0,1,2,3)
        second=('feedback',-1,2,3,0,1)
        counts,bank=r.fold({first:48,second:48,('raw',-1,2):r.M//5})
        self.assertEqual(counts['compatible'],97)
        self.assertEqual(bank,{first:96,('raw',-1,2):r.M//5})
        for other in ({},{second:47}):
            with self.assertRaises(ValueError):
                r.fold({first:48}|other)

    def test_expression(self):
        first=['add',2,['sub',3,1]]
        second=['sub',['add',3,2],1]
        self.assertEqual(r.tag(first),r.tag(second))
        with self.assertRaises(ValueError):
            r.tag(['min',0,['max',0,1]])

    def test_mutations(self):
        x=np.random.default_rng(9158721).integers(-3,4,size=(16,8,6)).tolist()
        y=[[-v[3] for v in lot] for lot in x]
        summary,bank=r.fold(r.solve(x,y)[0])
        self.assertEqual(bank,{('raw',-1,3):r.M//5})
        receipt=dict(summary,signs=[-1],masses=[r.M//5],weights=[1.],costs=[0],
                     full_support=True,posterior_complete=True,limited=False)
        r.verify(receipt,summary,bank,[3],x,y,True)
        for change in (dict(masses=[1]),dict(signs=[1]),dict(weights=[.5]),
                       dict(canonical=2),dict(posterior_complete=False)):
            with self.assertRaises(ValueError):
                r.verify(receipt|change,summary,bank,[3],x,y,True)
        with self.assertRaises(ValueError):
            r.solve(np.zeros((16,8,6),int),np.zeros((16,8),int))


if __name__=='__main__':
    unittest.main()
