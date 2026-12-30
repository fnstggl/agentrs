import unittest
from itertools import product
import numpy as np
from .discovery import candidate, Space, cube, pick, export
from .experiment import episode,terminal
from .program import factor, compile_graph, value
from .lookahead import choices
from .verify import execute
from .transfer import adapt
from .challenge import guard
from lab.graph import Program

class ProgramCase(unittest.TestCase):
    def test_all_three(self):
        x=cube(3)[:,::-1]
        for bits in product([0,1],repeat=8):
            tree=factor(bits,3)
            self.assertEqual(value(tree,x).tolist(),list(bits))

    def test_original_vm(self):
        x=cube(10)
        t=('|',('!',1),('^',3,('&',2,1)))
        raw=compile_graph(t,10)
        z=execute(raw,tuple(map(tuple,x.tolist())))
        self.assertEqual([Program.load(raw).run(row)[-1] for row in x.tolist()],z.tolist())
        self.assertNotIn('gather',raw)

    def test_collision_reopens(self):
        s=Space(cube(6))
        ids=[0,1,2,3]
        _,_,m=s.bank(ids,[0,1,1,0])
        self.assertTrue(all(m[s.k==1]>0))
        self.assertEqual(m.min(),0)
        new=export(s,candidate(s,ids,[0,1,1,0]))
        self.assertEqual(value(new,s.X[ids]).tolist(),[0,1,1,0])

    def test_final_block_reaches_open_arm_only(self):
        X=cube(6)
        a=list(range(8))
        def run(change):
            got=[]
            def port(i):
                bit=int(X[i,5]) ^ int(change and len(got)>=24)
                got.append(bit)
                return bit
            return episode(X,a,port,None,None,'blind')
        x,y=run(False),run(True)
        self.assertEqual(x[0],y[0])
        self.assertEqual(x[1][:24],y[1][:24])
        self.assertEqual(x[2]['live'],y[2]['live'])
        self.assertNotEqual(x[4]['live32'],y[4]['live32'])
        self.assertEqual(x[:4],run(False)[:4])
        self.assertEqual(run(False),run(False))  # same catalogue cache state

    def test_duplicate_predictions(self):
        s=Space(cube(6))
        ids=list(range(8))
        q=candidate(s,ids,[0,1,1,0,1,0,0,1])
        dp=tuple(np.concatenate([v]+[v[:1]]*96) for v in q[:4])+(q[-1],)
        for a,b in zip(choices(s,q,ids),choices(s,dp,ids)):
            np.testing.assert_allclose(a,b,atol=1e-12)

    def test_rebind_and_contradiction(self):
        X=cube(6)
        t=('^',1,2)
        f,e,count=adapt(t,X,X[:,3]^X[:,2],np.arange(6))
        self.assertEqual(e,0)
        self.assertEqual(count,30)
        self.assertEqual(value(f,X).tolist(),(X[:,3]^X[:,2]).tolist())
        self.assertFalse(guard([3,3,1,0,0,0,0,0,0,0.1,0,0]))

    def test_unsigned_interventions(self):
        from .relations import change
        x=cube(6)
        s=Space(x)
        ix=[0,1,2,3,4,5,7,9]
        y=(x[ix,4]^x[ix,5]).astype(np.uint8)
        r=candidate(s,ix,y)
        for data in [y,y.tolist()]:
            t=change(s,ix,data,r,None)
            self.assertEqual(value(t,x[ix]).tolist(),y.tolist())

    def test_entropy_duplicate_counterexample(self):
        from .host import episode as source
        X,Y,ids=source('scope',200)
        s=Space(X)
        for _ in range(2):
            a=candidate(s,ids,Y[ids])
            ids.append(pick(s,a,ids,True,legacy=True)[0])
        a=candidate(s,ids,Y[ids])
        b=tuple(np.concatenate([v]+[v[:1]]*96) for v in a[:4])+(a[-1],)
        self.assertNotEqual(pick(s,a,ids,True,legacy=True)[0],pick(s,b,ids,True,legacy=True)[0])
        self.assertEqual(pick(s,a,ids,True),pick(s,b,ids,True))
