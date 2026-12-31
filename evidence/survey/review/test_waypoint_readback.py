"""Tests on fabricated surfaces and movements only."""
import json
import unittest
from itertools import product
import numpy as np
from lab import waypoint
from lab.traverse import execute
if __package__:
    from . import survey_math as a,waypoint_math as w,waypoint_forward as f
    from . import read_waypoint as b,read_phase as p
else:
    import survey_math as a,waypoint_math as w,waypoint_forward as f
    import read_waypoint as b,read_phase as p


class Independent(unittest.TestCase):
    def test_equivalence(self):
        self.assertEqual(list(waypoint.representatives()),w.REPS)
        self.assertEqual(sorted(len(g) for g in w.GROUPS),24*[1]+[12])
        ids={z:i for i,c in enumerate(w.GROUPS) for z in c}
        for x,y in product(w.CODES,repeat=2):
            self.assertEqual(waypoint.same_reference(x,y),ids[x]==ids[y])
        # Exercise all eight-bit repeat / turn histories in the same field.
        words=[]
        for bits in product(range(2),repeat=8):
            q=[8,0]
            for rep in bits:
                q.append(q[-1] if rep else q[-1]^1)
            words.append(q+[1]*3)
        sig=[w.refer(words,code)[1].tobytes() for code in w.CODES]
        self.assertEqual(len(set(sig)),len(w.REPS))

    def test_bytes(self):
        field=np.random.default_rng(7978924).integers(2,size=576).tolist()
        paths=a.OPENING+[[i]+[0,2,3,3,3,0,1,1,2,1,3,0] for i in range(576)]
        for code in w.CODES:
            m=dict(kind='program',code=list(code),field=field)
            raw=w.encode(m).decode()
            self.assertEqual(raw,waypoint.build(m['code'],field).dump())
            out=w.simulate(m,paths)
            self.assertTrue(np.array_equal(w.execute(m,raw,paths),out))
            self.assertTrue(np.array_equal(execute(raw,paths),out))
            if code in w.TARGET.values():
                name=next(n for n,c in w.TARGET.items() if c==code)
                self.assertTrue(np.array_equal(out,a.predict(dict(kind=name,field=field),paths)))
        obj=json.loads(raw)
        obj['nodes'][12][-1][174]=575
        with self.assertRaises(ValueError):
            w.execute(m,a.canonical(obj).decode(),paths)

    def test_constraints(self):
        x=a.OPENING+[[0]+[0,0,2,2]*3,[2]+[2,2,0,0]*3]
        cases={}
        for c,z in product(w.REPS,product((0,1),repeat=3)):
            spec=dict(kind='program',code=list(c),field=list(z)+[0]*573)
            d=w.simulate(spec,x)
            cases.setdefault(d.tobytes(),set()).add(c)
        for key,expected in cases.items():
            d=np.frombuffer(key,dtype=np.int64).reshape(len(x),-1)
            out=w.feasible(x,-d)
            self.assertEqual({c for c,_,_ in out},expected)
            for c,ids,phase in out:
                self.assertEqual(np.flatnonzero(phase).tolist(),[0,1,2])
                self.assertEqual(len(set(ids[:3])),1)
                z=dict(kind='program',code=list(c),field=(phase>0).astype(int).tolist())
                self.assertTrue(np.array_equal(w.simulate(z,x),d))

    def test_masks(self):
        labels=np.zeros((2,576),np.int8)
        labels[:,:50]=1
        labels[1,10:25]=-1
        batch=f.frames(labels,16)
        self.assertTrue(np.array_equal(batch[:,0],labels))
        self.assertTrue(np.array_equal(batch[:,1:].sum(1),labels*3))
        raw=np.zeros(batch.shape,dtype=np.float32)
        inv=np.array([0,1,0])
        loss=(np.logaddexp(0.,-batch[:,:1]*raw[:,1:])*
              ((batch[:,:1]!=0)&(batch[:,1:]==0))).sum((1,2)).astype(float)/50
        log=dict(logits=a.sha(raw.tobytes()),loss=loss[inv].tolist(),
                 fill=[np.packbits(v>0).tobytes().hex() for v in labels[inv]])
        f.check_forecast(log,batch,inv,raw)
        raw[:,0,384]=1
        with self.assertRaises(ValueError):
            f.check_forecast(log,batch,inv,raw)

    def test_bounds(self):
        self.assertEqual(p.branching(3,380,3),dict(width=12,branch_calculations=21,
                                                   omitted_branches=0,prunings=0))
        self.assertEqual(p.branching(6,575,3),dict(width=4,branch_calculations=93,
                                                   omitted_branches=36,prunings=9))
        cost=dict(cpu=2.,kib=50,wall=3.)
        self.assertEqual(b.total(cost,cost),dict(cpu=4.,kib=50,wall=6.))


if __name__=='__main__':
    unittest.main()
