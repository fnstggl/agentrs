"""Synthetic-only tests for connected menus and pre-reply decisions."""
import unittest
import numpy as np
from survey import investigate
if __package__:
    from . import survey_math as a,read_investigate as b
else:
    import survey_math as a,read_investigate as b


class Buy(unittest.TestCase):
    def setUp(self):
        self.x=a.OPENING+[[0]*13,[12]+[1,3,2,0]*3]
        self.rng=np.random.default_rng(512233)

    def test_connected(self):
        for x in [self.x,self.x+[[575]+[0,1,2,3]*3,[33]+[3,0]*6]]:
            paths,pos,used=b.menu(x)
            self.assertTrue(np.isin(pos,used).any(1).all())
            for w in paths.tolist():
                a.word(w,12,len(x))
            for ours,reference in zip((paths,pos,used),investigate.menu(x),strict=True):
                self.assertTrue(np.array_equal(ours,reference))

    def test_geometry(self):
        _,pos,_=b.menu(self.x)
        grid=self.rng.integers(-1,2,size=576)
        z=self.rng.integers(-31,32,size=576)
        features=b.features(grid,z,pos)
        self.assertEqual(features.shape,(256,36))
        np.testing.assert_allclose(features,b.features(grid,z,pos,True),rtol=2e-13,atol=2e-13)
        changed=b.features(-grid,z[::-1],pos)
        self.assertTrue(np.array_equal(changed[:,:12],features[:,:12]))

    def test_buyer_independence(self):
        w=self.rng.standard_normal((32,12)).tolist()
        params=dict(mean=[0]*12,std=[1]*12,layers=[w,[0]*32,[list(range(32))],[1]])
        policy=dict(fits={'blindpath':dict(sha=a.sha(params),parameters=params)})
        for k in ('spread','blindpath'):
            outputs=[]
            for y in ([[1]*12 for _ in self.x],[[-2]*12 for _ in self.x]):
                outputs.append(b.choose(k,self.x,y,policy,None,None))
            self.assertEqual(*outputs)
        p=self.rng.standard_normal((50,36))
        q=p.copy()
        q[:,12:]=1e9
        np.testing.assert_array_equal(b.score(params,p),b.score(params,q))

    def test_order_test(self):
        x=self.x[:3]
        f=[0]*576
        f[1]=1
        choices=[dict(kind='lag',field=f),dict(kind='run',field=f),dict(kind='key',direction=0)]
        for z,m in enumerate(choices):
            y=-a.predict(m,x)
            path,info=b.branch(x,y,False)
            self.assertEqual(info['kind'],'test')
            self.assertEqual(a.predict(m,[path])[0,:3].tolist(),info['alternatives'][z])
            self.assertEqual(b.branch(x,y,True)[1]['kind'],'cover')


if __name__=='__main__':
    unittest.main()
