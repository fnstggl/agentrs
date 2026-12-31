"""Small fixtures. No extra acquisitions."""
from collections import Counter
import unittest
import numpy as np
from conduit.review import conduit_math as c
if __package__:
    from . import bank_read as b
else:
    import bank_read as b


class Checks(unittest.TestCase):
    def test_packed_and_retimed(self):
        rng=np.random.default_rng(82744)
        x=rng.integers(0,1<<30,size=(16,8))
        v=rng.integers(0,2,size=(16,8))
        rows=[rng.permutation(30).tolist() for _ in range(7)]
        for mode in (1,2):
            loss,_=b.simulate(rows,mode,x,v)
            codes=b.paths(rows,mode)
            for i,row in enumerate(rows):
                self.assertEqual(loss[i],int((c.feature([mode,row],x)!=v).sum()))
                terms=c.routes(tuple(row))
                expected=(terms[0]<<(30 if mode==2 else 0))|terms[1]
                self.assertEqual(codes[i].tolist(),sorted(expected))
            q=rows[0][:]
            q[0],q[5]=q[5],q[0]
            self.assertTrue(np.array_equal(codes[0],b.paths([q],mode)[0]))
            q[12],q[14]=q[14],q[12]
            self.assertFalse(np.array_equal(codes[0],b.paths([q],mode)[0]))

    def test_minimum_ties(self):
        rule='guided'
        offered=dict(mode=1,errors=[1,0,0],offers=[list(range(30))]*3,center=2)
        table={rule:(np.zeros(60),np.zeros((60,60)),'x')}
        _,meta=b.decision(offered,rule,table)
        self.assertEqual(meta['index'],1)
        self.assertEqual(meta['target'],[12,14])
        offered['center']=0
        with self.assertRaises(ValueError):
            b.decision(offered,'center',table)

    def test_single_mutation(self):
        z=dict(mode=0,errors=[0],offers=[[3]],work=dict(singles=30,error=0),center=0)
        d=dict(z,sha=c.sha(z),cost=dict(cpu=.01,wall=.02,kib=64))
        args=['long',[],[],(0,3),None,None,None,None,Counter()]
        b.verify_bank(d,*args)
        d['errors'][0]=1
        with self.assertRaises(ValueError):
            b.verify_bank(d,*args)

    def test_full_opening(self):
        x=[[0]*8]+[[1<<(i%30) for i in range(start,start+8)] for start in range(0,32,8)]
        x+=[[c.FULL]*8]
        for m in (1,2):
            y=(1^c.feature([m,list(range(30))],x)).tolist()
            self.assertEqual(b.timing(x,y),(m,None))


if __name__=='__main__':
    unittest.main()
