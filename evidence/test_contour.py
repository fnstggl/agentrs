from lab.graph import Program
import unittest,json
from lab.contour import *
from lab.contour_batch import batch,hit
from lab.contour_host import history,questions
from lab.contour_trial import deploy,restart,cut

class TestContour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cal,job=history(1401)
        cls.T,cls.log=teach(cal,[job(i,k)[:2] for i,k in enumerate(('keep','second'))])
        cls.terms,_,cls.cuts=catalog(cls.T)
        cls.task=staticmethod(job)

    def test_proof(self):
        self.assertEqual(len(self.cuts),10)
        self.assertEqual(len(self.terms),18)
        Z=np.indices((11,11,11)).reshape(3,-1)
        self.assertEqual(len({values(t,Z,self.T).tobytes() for t in self.terms}),18)
        bad=self.T.copy()
        bad[0,1,2]=bad[0,2,1]=(bad[0,1,2]+1)%11
        self.assertIsNone(factors(bad))

    def test_ambiguous(self):
        start,fn,_=self.task(7,'center')
        alt,g,_=self.task(7,'alternate')
        self.assertEqual(start,alt)
        self.assertEqual(list(map(fn,start[0])),list(map(g,start[0])))
        self.assertNotEqual(list(map(fn,start[2])),list(map(g,start[2])))

    def test_cut_and_refit(self):
        data,fn,(a,b,c)=self.task(7,'center')
        donor=(0,a,b)
        t,X,Y,h,_,_=acquire(self.T,self.terms,donor,data,fn)
        self.assertEqual(len(leaves(t)),5)
        for n in [16,32]:
            z,_=restart(self.T,self.terms,donor,X[:n],Y[:n])
            u,*_=batch(self.T,X[:n],Y[:n],donor)
            self.assertEqual(set(leaves(z)),set(leaves(u)))
        good=compile_graph(t,self.T)
        bad,loc,old=cut(good,donor,t)
        o=json.loads(bad)
        o['nodes'][loc][2]=old
        words=questions(1401,7)
        v,w,q=deploy([good,bad,Program(o).dump()],words)
        self.assertEqual(v,q)
        self.assertNotEqual(v,w)
        self.assertEqual(v,list(map(fn,words)))

    def test_pool(self):
        r=np.random.default_rng(12)
        x=r.integers(0,11,(32,64))
        y=x[np.arange(32),np.arange(32)%3]
        self.assertIn([0,1,2],hit(x,y).tolist())

    def test_split(self):
        g=[[0,1],[2,3]]
        B=[np.array([[0,2,0,1]])]
        self.assertEqual(len(split(B,g,[[0],[1],[2],[3]])[0]),8)
