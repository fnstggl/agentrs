import unittest
from lab.rack_run import *
from lab.graph import Program
from itertools import product


class Edit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g,_=source(122)
        cls.s=Search(cls.g)
        cls.model,cls.blind=practice(cls.s,stream(122,0,5))

    def test_backend(self):
        s=self.s
        words=offers(stream(122,1,3),[],20)
        H=np.concatenate([s.lib[::93],s.cross(np.array([1,15,104]),np.array([2,99]))])
        for h,col in zip(H,s.preds(H,words).T):
            p=Program.load(compile_edit(self.g,s.edits(h),divmod(int(h[2]),2)).dump())
            self.assertEqual(col.tolist(),[p.run(w+(0,))[-1] for w in words])

    def test_every_boolean_node(self):
        s=self.s
        for a in s.keys:
            for i,k in enumerate(s.spec[a]):
                p=compile_edit(self.g,[k] if k else [])
                st=tuple(int(i>>j)&1 for j in range(s.n))
                z=p.step(st,a)[0]
                self.assertEqual(int(s.tables[a][i,i%64]),sum(v<<j for j,v in enumerate(z)))

    def test_batch(self):
        s=self.s
        d=device(122,1,'double')
        rows=[(w,read(d,w)) for w in offers(stream(122,1,2),[],12)]
        all_h=np.vstack((s.cross(np.arange(s.m),np.arange(s.m)),s.lib[s.lib[:,2]!=0]))
        self.assertTrue(np.array_equal(s.start(rows),all_h[s.agree(all_h,rows)]))

    def test_policy(self):
        r=one(122,0,'interaction',self.g,self.model,self.blind,True)
        s=Search(self.g)
        opening=r['words'][:8]
        def run(cut):
            log=[]
            d=device(122,0,'interaction')
            rows,H=acquire(s,self.model,opening,lambda w:read(d,w),stream(122,0,3),log.append,cut=cut)
            return rows,H,log
        rows,h,log=run(False)
        self.assertEqual(log,r['trace'])
        self.assertEqual(rows,r['words'][:16])
        self.assertNotEqual(rows,run(True)[0])
        self.assertEqual(s.edits(s.pick(h)),r['structure'])
        self.assertEqual(r['read']['16']['arms']['online']['artifact'],r['read']['16']['arms']['restart']['artifact'])
