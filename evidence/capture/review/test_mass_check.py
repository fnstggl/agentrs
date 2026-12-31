"""Direct finite controls for the source-prior counter."""
import unittest
from collections import Counter
from itertools import product
import operator
import numpy as np
if __package__:
    from . import mass_check as m
else:
    import mass_check as m


def simulate(p,q,g,h,copy):
    out=[]
    for t in range(len(p)):
        if t%8==0:a=b=0
        if copy:
            a,b=p[t] if g[t]>0 else b,q[t] if h[t]>0 else a
        else:
            a,b=p[t] if g[t]>b else a,q[t] if h[t]>a else b
        out.append(max(a,b))
    return out


class Test(unittest.TestCase):
    def test_members(self):
        x=np.random.default_rng(852112).integers(-3,4,(32,8,6),dtype=np.int8)
        (p,_),(g,_)=m.expressions(x)
        key=m.indexer(x,p,g)
        first=[['add',0,['add',1,2]],1,['min',1,2],0]
        other=[['add',['add',2,0],1],0,['min',2,1],1]
        second=[['max',2,['sub',3,4]],0,['sub',1,0],1]
        one=[first,second]
        two=[[second[0],1,second[2],0],other]
        self.assertEqual(key(one,-1),key(two,-1))
        support={key(one,1):48,key(one,-1):64}
        record=dict(canonical=2,total_mass=112,survivors=[one,two],signs=[1,-1],
                    masses=[48,64],posterior_complete=True)
        self.assertEqual(m.verify_members(record,support,key),2)
        for changes in (dict(masses=[64,48]),dict(signs=[-1,-1]),dict(canonical=1),
                        dict(posterior_complete=False)):
            with self.assertRaises(ValueError):
                m.verify_members(record|changes,support,key)

    def test_scalar(self):
        rng=np.random.default_rng(812553)
        for copy in (False,True):
            for i in range(40):
                g=rng.integers(-9,10,size=(7,16))
                g[1]=g[0]
                g[3]=0
                weights=list(range(1,8))
                p,q=rng.integers(-6,7,size=(2,16)).tolist()
                if i%4==0:q=p
                if i%5==0:p=[0]*16
                if i%7==0:q=[0]*16
                rows=g.tolist()
                matrix=[(simulate(p,q,a,b,copy),u*v) for a,u in zip(rows,weights)
                        for b,v in zip(rows,weights)]
                y=matrix[i][0]
                expected=sum(w for trace,w in matrix if trace==y)
                actual=m.pair_mass(p,q,y,copy,rows,weights,m.thresholds(g),Counter())
                self.assertEqual(expected,actual)
                self.assertIn((0,1),m.candidates(np.array([p,q]),y))

    def test_commissioning(self):
        # All columns coincide at the sole nonzero tick. Each trigger-binding
        # contributes the same 32 operator/association choices.
        ops=(operator.add,operator.sub,min,max)
        positive=sum(int(y>0) for a,b in product(ops,repeat=2)
                     for y in (b(a(3,3),3),b(3,a(3,3))))*120
        both=3840*120
        zero=(3840-positive)*120+positive*30
        below_six=both-positive*30
        x=np.zeros((2,8,6),int)
        x[-1,-1]=3
        for sign in (1,-1):
            for end,total in [(3,below_six**2-zero**2),(6,both**2-below_six**2)]:
                y=np.zeros((2,8),int)
                y[-1,-1]=sign*end
                result,_=m.count(x,y)
                expected=[total,0] if sign==1 else [0,total]
                self.assertEqual(result['by_sign']['guard'],expected)
                self.assertEqual(result['by_sign']['copy'],expected)
                self.assertEqual(result['compatible'],2*total+6*(end==3))
                self.assertEqual(result['total_mass'],2*total+3*both**2*(end==3))

    def test_uninformative(self):
        record,_=m.count(np.zeros((1,8,6),int),np.zeros((1,8),int))
        self.assertTrue(record['sign_tie'])
        self.assertEqual(record['by_sign'],dict(raw=[6,0],guard=[m.PAIR,0],copy=[m.PAIR,0]))

    def test_mutation(self):
        x=np.zeros((2,8,6),int)
        y=np.zeros((2,8),int)
        x[0,0,1]=1
        x[1,0,1]=-1
        y[0,0],y[1,0]=1,-1
        result,_=m.count(x,y)
        self.assertEqual(result['total_mass'],m.PAIR//5)
        ok=dict(result,complete=True,counted=result['by_sign'],raw_count=1,
                guard_count=0,copy_count=0,posterior_complete=True,masses=[m.PAIR//5])
        m.verify(ok,result)
        for field,value in [('complete',False),('compatible',2),('raw_count',2),
                            ('total_mass',result['total_mass']+1),('masses',[1])]:
            with self.assertRaises(ValueError):
                m.verify(dict(ok,**{field:value}),result)


if __name__=='__main__':
    unittest.main()
