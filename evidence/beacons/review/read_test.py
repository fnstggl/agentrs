"""Independent fixtures for causal emission, posterior integration and record integrity."""
import unittest
import numpy as np
if __package__:
    from . import read_math as m, read_rings as r, read_deploy as d, read_active as a
else:
    import read_math as m, read_rings as r, read_deploy as d, read_active as a


class Checks(unittest.TestCase):
    def test_pre_response(self):
        spec=r.neutral()
        spec[1][0]=[1,2,1]
        # Poll 1, 2, 0, 1, 0. Changing a current reply changes only later forecasts.
        x=[[3,5,1,3,1]]*2
        y=[[-1,1,1,-1,1],[-1,1,-1,1,1]]
        _,z=m.trajectory(spec,x,y=y)
        np.testing.assert_equal(z[:,2],[1,1])
        np.testing.assert_equal(z[:,4],[-1,1])
        spec[1][0][-1]=2
        _,z=m.trajectory(spec,x,y=y)
        np.testing.assert_equal(z[:,2],[-1,-1])
        np.testing.assert_equal(z[:,4],[-1,1])
        spec[1][0][-1]=-4
        _,z=m.trajectory(spec,x,y=y)
        np.testing.assert_equal(z[:,2],[-1,-1])
        spec[1][0]=[0,2,1]
        with self.assertRaises(ValueError):
            m.trajectory(spec,x,y=y)

    def test_equality_threshold(self):
        f,_=m.trajectory([10,[]],[[1,0]],u=[[.75,.25]])
        self.assertEqual(f.tolist(),[[-1,-1]])

    def test_occupancy(self):
        def covered(j):
            return 1-(1-(1-j/10)**24)/(24*j/10)
        s,a,b,c,u=r.occupancy()
        self.assertTrue(r.close((s,a,b,c,u),(covered(1),covered(2),
            2*covered(1)-covered(2),covered(3)/3,covered(2)/2),1e-13))

    def test_counts(self):
        rows=[[2,4,1,2,1,3,5,7,9,8,3,1]]*2
        answers=[[1,-1,1,1,-1,1,1,1,-1,1,-1,1],[-1,1,1,1,-1,-1,1,-1,1,1,1,-1]]
        values=r.contributions(rows,answers)
        first=r.data(values,1)
        second=r.data(r.contributions(rows[1:],answers[1:]),1)
        full=r.data(values,2)
        for p,q,s in zip(first,second,full):
            np.testing.assert_equal(p+q,s)
        table=r.catalog(1731)[0][:,:3]
        ctrl,post,cases=r.posterior(full,table)
        direct=np.zeros_like(post)
        def ratio(spec,h):
            return np.prod([1+h*z*a/2 for x,y in zip(rows,answers)
                    for z,a in zip(m.scalar(spec,x,y),y)])
        for law in (3,4):
            for j in range(3):
                for sign,h in enumerate((1,-1)):
                    direct[law-3,sign,j]=ratio(r.emission(law,j,table),h)/6
        old=np.array([[ratio([j,[]],h)/(1 if j==10 else 20) for h in [1,-1]]
                      for j in [10,*range(10)]])
        scale=old.sum()+direct.sum()
        np.testing.assert_allclose(ctrl,old/scale)
        np.testing.assert_allclose(post,direct/scale)
        self.assertAlmostEqual(cases.sum(),1)
        posterior=(ctrl,post,cases)
        lib,code=r.catalog(1731)
        # A forged catalog signature fails even when the posterior numbers are correct.
        bad=dict(cases=cases,cycles=len(lib[0]),seed=1731,assignments=code[::-1],
                 peak=max(ctrl.max(),post.max()))
        with self.assertRaises(ValueError):
            r.evidence(bad,posterior,1731)

    def test_joint_responses(self):
        table=r.catalog(713)[0][:,:2]
        atoms=(np.array([1,2]),table.T,np.array([-1,-1]),np.array([1,-1]),np.array([.5,.5]))
        word=[0,1,3,5,7,9,11,13,15,17,18,16]
        _,z,mixture=a.distribution(word,atoms)
        for j in [0,1,3,918,4095]:
            y=a.BIT[:12,j].tolist()
            for law in (0,1):
                raw=m.scalar(r.emission(law+3,law,table),word,y)
                self.assertEqual(int(z[law,j]),np.prod(2+(1-2*law)*np.array(raw)*y))
        self.assertEqual(mixture.sum(),4**12)

    def test_grade_mutation(self):
        y=np.array([[1,-1,1]])
        f=np.array([[1,1,1]])
        truth=np.array([[-1,-1,1]])
        tape=dict(x=[[1,1,1]],y=y.tolist(),ok=True)
        fee=dict(cpu=.01,wall=.02,kib=15)
        brief=dict(sha='test',cost=fee)
        actual=d.summary(f,1,truth)
        self.assertEqual(actual['floor'],4)
        self.assertEqual(actual['relaxed'],3)
        stored=dict(actual,head=1,artifact='test',ok=True,q=1-8/12,
                    fee=fee,execution=fee,prefix=m.sig([tape['x'],tape['y']]))
        # The release reader enforces the actual twelve-poll width.
        for key in ('x','y'):
            tape[key][0]*=4
        stored['prefix']=m.sig([tape['x'],tape['y']])
        d.grade(tape,brief,1,np.tile(f,(1,4)),f,truth,stored,d.Counter())
        for fault in [dict(head=-1),dict(ok=False),dict(sse=0),dict(error='ff'),
                      dict(prefix='changed'),dict(fee=dict(fee,cpu=5))]:
            with self.assertRaises(ValueError):
                d.grade(tape,brief,1,np.tile(f,(1,4)),f,truth,{**stored,**fault},d.Counter())


if __name__=='__main__':
    unittest.main()
