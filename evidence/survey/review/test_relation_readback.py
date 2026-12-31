"""Fabricated fixtures for paired decisions, aliasing, legality, and bounds."""
import unittest
import numpy as np
from lab import relative
from lab.traverse import execute
from survey.relate import compress
if __package__:
    from . import survey_math as a,waypoint_math as w,relative_math as r,read_calibration as c
else:
    import survey_math as a,waypoint_math as w,relative_math as r,read_calibration as c


class Verify(unittest.TestCase):
    def test_direct_count(self):
        rng=np.random.default_rng(731327)
        q=rng.integers(-31,32,size=(3,24,24))
        t=rng.integers(-1,2,size=q.shape)
        out=c.pairs(q,t)
        expected=np.zeros_like(out)
        for sample in range(3):
            for y in range(24):
                for x in range(24):
                    for dy,dx in c.OFFSETS:
                        y2,x2=(y+dy)%24,(x+dx)%24
                        p,s=q[sample,y,x],q[sample,y2,x2]
                        if p*s>=0 or max(abs(p),abs(s))==31:
                            continue
                        group=next(j for j,z in enumerate(c.RANGES) if dx*dx+dy*dy<=z)
                        for shift in range(2):
                            target=t[sample-shift,y,x]*t[sample-shift,y2,x2]
                            if target:
                                expected[shift,group,int(target<0),-p*s]+=1
        self.assertTrue(np.array_equal(out,expected))
        for i in range(7):
            same,other=out[0,i]
            risk=[sum(same[j+1:])+sum(other[:j+1]) for j in range(901)]
            self.assertEqual(c.solution(out[0])['tau'][i],risk.index(min(risk)))

    def test_template(self):
        paths=a.fresh(8509912)
        rng=np.random.default_rng(810291)
        for j,code in enumerate(w.CODES):
            spec=dict(code=list(code),values=rng.integers(-31,32,size=576).tolist(),
                      tau=r.GEOM,blank=j%2==1,cut=j%3==1)
            spec['values'][::5]=[0]*116
            vm=relative.build(**spec)
            graph,arm=r.artifact(spec)
            self.assertEqual(compress(vm.dump()),arm['raw'])
            expected=r.predict(w.refer(paths,code),spec)
            self.assertTrue(np.array_equal(expected,r.execute(graph,paths)))
            self.assertTrue(np.array_equal(expected,execute(vm.dump(),paths)))

    def test_upper(self):
        values=np.zeros(576,int)
        values[:10]=[-31,0,-1,2,4,-2,3,4,-25,29]
        spec=dict(values=values.tolist(),tau=[0]*7,blank=False,cut=False)
        pair=np.array([np.arange(9)]),np.array([np.arange(1,10)])
        truth=np.array([[1,2,1,1,1,2,2,1,1]])
        best=max(np.count_nonzero(r.predict(pair,dict(spec,tau=[j]*7))==truth) for j in range(901))
        self.assertEqual(best,r.held_upper(pair,spec,truth))

    def test_triangles(self):
        lag=r.support(w.TARGET['lag'])
        run=r.support(w.TARGET['run'])
        self.assertTrue(np.array_equal(lag[0],r.u.DIST[0]<=4))
        grid=np.arange(576)
        self.assertTrue(np.array_equal(run[0],(grid<24)|(grid%24==0)))
        values=[0]*576
        values[0],values[1],values[2]=1,-1,0
        spec=dict(values=values,tau=[0]*7,blank=False,cut=False)
        z=r.relations(spec)
        self.assertEqual(r.primary_triangle(z),dict(sites=[0,1,2],bits=[1,0,0]))
        self.assertEqual(r.restricted_triangle(z,run&lag),[0,1,2])
        values[1],values[250]=0,-1
        z=r.relations(spec)
        self.assertIsNotNone(r.primary_triangle(z))
        self.assertIsNone(r.restricted_triangle(z,run|lag))

    def test_sham(self):
        values=list(range(-31,32))*9+[0]*9
        spec=dict(values=values,tau=r.GEOM,blank=False,cut=False)
        sham=dict(spec,values=[-v for v in values],blank=True)
        self.assertTrue(np.array_equal(r.relations(spec),r.relations(sham)))
        self.assertFalse(np.array_equal(r.relations(spec),r.relations(dict(sham,blank=False))))


if __name__=='__main__':
    unittest.main()
