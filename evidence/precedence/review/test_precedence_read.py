import unittest
from collections import Counter
from itertools import product
import numpy as np
if __package__:
    from . import precedence_math as m, precedence_read as r
else:
    import precedence_math as m, precedence_read as r


def literal(mode,p,word):
    """Close a strict order by repeated composition after every accepted operation."""
    edges=set()
    report=[]
    for key in word:
        a,b=m.ARCS[p[key]]
        collision=(b,a) in edges
        report.append(int(collision))
        if collision:
            if mode==2:
                continue
            edges={e for e in edges if e[1]!=a}
        edges.add((a,b))
        while True:
            new={(i,j) for i,u in edges for v,j in edges if u==v}
            if new<=edges:
                break
            edges.update(new)
        if any(i==j for i,j in edges):
            raise ValueError('self cycle')
    return report


class Check(unittest.TestCase):
    def test_strict(self):
        ident=list(range(30))
        keys=[i for i,(a,b) in enumerate(m.ARCS) if max(a,b)<3]
        fixtures=list(product(keys,repeat=5))
        for mode in (2,3):
            oracle=[literal(mode,ident,w) for w in fixtures]
            np.testing.assert_array_equal(m.simulate([mode,ident],fixtures),oracle)
            p=m.rng(1934).permutation(30).tolist()
            words=m.rng(675).integers(30,size=(32,36)).tolist()
            np.testing.assert_array_equal(m.simulate([mode,p],words),[literal(mode,p,w) for w in words])

    def test_minimum(self):
        # Three-token prefixes cover all lengths below four through padding.
        words=np.indices((30,30,30)).reshape(3,-1).T
        p=list(range(30))
        q=p.copy()
        q[0],q[5]=q[5],q[0]
        s=p.copy()
        s[0],s[1]=s[1],s[0]
        base=[3,p]
        ref=m.simulate(base,words)
        for other,length in (([0,[]],2),([1,[]],2),([2,p],3),([3,q],3),([3,s],2),
                             ([3,m.TRANSPOSE.tolist()],4)):
            where=np.flatnonzero((ref!=m.simulate(other,words)).any(axis=0))
            self.assertEqual(length,1+int(where[0]) if len(where) else 4)
            sep=m.separator(base,other)
            self.assertEqual(len(sep),length)
            a,b=(m.simulate(spec,[sep])[0] for spec in (base,other))
            self.assertEqual(np.flatnonzero(a!=b).tolist(),[length-1])

    def test_actions(self):
        rng=m.rng(32561)
        w=rng.integers(30,size=(11,36))
        for mode,aliases in ((2,1440),(3,720)):
            p=rng.permutation(30).tolist()
            s=[mode,p]
            alternatives=m.orbits()[:aliases,p]
            self.assertTrue((m.orders(mode,alternatives,w)==m.simulate(s,w)).all())
            mirrored=[mode,m.TRANSPOSE[p].tolist()]
            self.assertEqual(m.equivalent(s,mirrored),mode==2)
            self.assertEqual(m.separator(s,mirrored) is None,mode==2)
            self.assertTrue(np.all(m.orbits()[1:]-np.arange(30)!=0,axis=1).any())

    def test_probe(self):
        # One conflict among 18 distinct commands follows from the 15-comparison maximum.
        for _ in range(12):
            p=m.rng(413+_).permutation(30).tolist()
            for mode in (2,3):
                u,v=m.simulate([mode,p],r.WITNESS)
                self.assertEqual(bool(u[1::2].sum()+v[13::2].sum()),mode==2)

    def test_confounds(self):
        spec,h=m.draw(1221,'Protect')
        x=m.OPEN+[[0]*24]*30
        y=(m.simulate(spec,x)^m.noise(1221)^h).tolist()
        cost=dict(kib=800,cpu=.001,wall=.002)
        t=dict(g=1221,k='Protect',x=x,y=y,sha=m.sha([x,y]),ok=True,cost=cost,
               moves=832,orders=32,replies=768,requests=768)
        r.validate(t,Counter())
        e=m.evidence(spec,h,t)['16']
        self.assertEqual(e['equal'],435)
        self.assertEqual(e['identical_clean'],435)
        self.assertAlmostEqual(e['mass_upper'],1/436)
        y[5][1]^=1
        with self.assertRaises(ValueError):
            r.validate(dict(t,sha=m.sha([x,y])),Counter())

    def test_head_and_tariff(self):
        paid=np.zeros((1,24),dtype='u1')
        tape=dict(ok=True,x=m.OPEN[:1],y=[[0]*12+[1]*12])
        feature=np.zeros((256,36),dtype='u1')
        truth=1-feature
        zero=dict(cpu=0.,wall=0.,kib=1)
        arm=dict(cost=dict(zero,cpu=5.),sha='synthetic')
        row=dict(artifact='synthetic',prefix=m.sha([tape['x'],tape['y']]),fee=zero,
                 execution=zero,ok=True,hits=0,exact=0,tail=0,head=0,q=0.,floor=0,
                 mask='00'*(feature.size//8),feature=m.sha(feature.tobytes()),
                 prediction=m.sha(feature.tobytes()))
        stats=Counter()
        r.score(tape,arm,row,1,paid,feature,truth,stats)
        self.assertEqual(stats['ties'],1)
        for bad in ({'fee':dict(zero,cpu=.001)},{'mask':'10'+row['mask'][2:]},{'head':1}):
            with self.assertRaises(ValueError):
                r.score(tape,arm,dict(row,**bad),1,paid,feature,truth,stats)

    def test_byte_tamper(self):
        vm=r.Program(dict(initial=[30],nodes=[['input'],['read',0],['compare',0,1],
                    ['constant',1],['constant',0],['select',2,3,4],['write',0,0]],out=5))
        raw=vm.dump()
        a=dict(spec=[0,[]],raw=raw,sha=m.sha(raw.encode()),bytes=len(raw),cells=1,nodes=7,charge=7)
        r.replay(a,m.OPEN,m.future(239),Counter())
        with self.assertRaises(ValueError):
            r.fees(dict(a,charge=6))
        bad=raw.replace('[30]','[0]')
        with self.assertRaises(ValueError):
            r.fees(dict(a,raw=bad,bytes=len(bad),sha=m.sha(bad.encode())))


if __name__=='__main__':
    unittest.main()
