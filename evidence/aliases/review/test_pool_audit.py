"""Independent fixtures for the pooled risk audit. No acquired test traces."""
from random import Random
import unittest
import numpy as np

if __package__:
    from . import pool_audit as a,pool_probe_check as b
else:
    import pool_audit as a
    import pool_probe_check as b


class ReplayTests(unittest.TestCase):
    def test_probabilities(self):
        post=a.Distribution()
        post.accept([[0]],0)
        post.accept([[1,1],[1]],1)
        post.prepare()
        self.assertEqual(post.mass,[a.N*226*v for v in (2,1,1,1)])
        post.accept([[1,0,3],[0,1],[1]],0)
        post.prepare()
        self.assertEqual(post.misses.sum(axis=1).tolist(),[a.N*4//66]*2)
        for ix,row in enumerate(post.order):
            err=post.misses[ix,row]
            self.assertTrue(np.all(err[:-1]<=err[1:]))

    def test_object_reference(self):
        rng=Random(83701)
        words=[]
        for _ in range(55):
            w=[]
            for _ in range(rng.randrange(13)):
                i,j=rng.sample(range(4),2)
                w.append([i,rng.randrange(2)] if rng.randrange(3)==1 else [i,j,rng.randrange(4096)])
            words.append(w+[[rng.randrange(4)]])
        models=np.ones((139,6),dtype='u4')
        for i in range(len(models)):
            models[i,:2]=(i%4,(i//4)%2)
            if i%4>=2:
                models[i,2:]=a.rules()[rng.randrange(a.N)]
                for j in range(2,6):
                    if rng.randrange(4)==0:
                        models[i,j]=1
        result=a.predictions(models,a.encode(words))
        for i,row in enumerate(models):
            _,clauses=a.unpack(row)
            for j,w in enumerate(words):
                active=(any(mask>>p&mask>>q&1 and not (mask>>r&1) for p,q,r in clauses)
                        for mask in (op[2] for op in w if len(op)==3))
                self.assertEqual(result[j,i],a.single(int(row[0]),w,active,int(row[1])))

    def test_aliases(self):
        c=next(iter(a.rules()))[0]
        a1=[2,0,c,1,1,1]
        a2=[2,0,1,c,1,1]
        v=a.distinct([a1,a2,a1])
        self.assertEqual(len(v),2)
        self.assertEqual(a.unpack(v[0]),a.unpack(v[1]))
        self.assertTrue((np.diff(a.predictions(v,a.histories(21922,30)),axis=1)==0).all())

    def test_multiple(self):
        form=[[0,1,0],[1,-2,-1],[2,0,1],[0,-1,-1]]
        w=b.concrete(form,[3,56])
        self.assertEqual(w,[[0,1,3],[1,1],[2,0,56],[0,0],[0]])
        all_copies=[[1,0,3]]*5+[[1]]
        self.assertEqual(a.signature(all_copies)[:4],(0,0,0,0))


if __name__=='__main__':
    unittest.main()
