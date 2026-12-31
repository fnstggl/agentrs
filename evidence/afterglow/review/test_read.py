"""Disjoint fixtures and failures for the independent reader."""
import unittest
import json
from collections import Counter
import numpy as np
if __package__:
    from .read_world import (OPEN,binary,ols,pack,quality,scalar,sha,signal,world)
    from .read_witness import check
    from .read_machine import lower,Machine
    from .read_deploy import score
    from .read_static import static,losses
    from .read_exposure import ceiling
else:
    from read_world import OPEN,binary,ols,pack,quality,scalar,sha,signal,world
    from read_witness import check
    from read_machine import lower,Machine
    from read_deploy import score
    from read_static import static,losses
    from read_exposure import ceiling


class ReadTests(unittest.TestCase):
    def test_history(self):
        self.assertEqual(check()['values'],[[0,0,1],[0,0,0]])

    def test_encoding(self):
        self.assertEqual(pack([[31,1023,8191,0]]).tolist(),[[0,287,31,287,255,287,0,256]])
        for value in (-1,8192,True):
            with self.assertRaises(ValueError):
                pack([[value]])

    def test_graphs(self):
        r=np.random.default_rng(46)
        for label in ('Keep','Code','Route','Fade','Trail'):
            s,_,_=world(321,label)
            graph=Machine(lower(s))
            graph.proof(s)
            w=r.integers(8192,size=(8,15))
            self.assertEqual(signal(s,w)[0].tolist(),[scalar(s,t)for t in w.tolist()])
            state=np.zeros((graph.n,len(w)),dtype='i8')
            for j,t in enumerate(pack(w).T):
                state,ans=graph.step(t,state)
                if j%2:
                    self.assertTrue(np.array_equal(ans,signal(s,w)[0][:,j//2]))
                else:
                    self.assertTrue((ans==0).all())

    def test_projection_rejects(self):
        s=world(49,'Trail')[0]
        raw=lower(s)
        altered=json.loads(raw)
        # Corrupt a delayed source, keeping table widths and types unchanged.
        old=next(v for v in altered['nodes'] if v[0]=='read' and v[1]>=5)
        old[1]=5+(old[1]-4)%5
        with self.assertRaises(ValueError):
            Machine(binary(altered).decode()).proof(s)
        altered=json.loads(raw)
        altered['nodes'][6][2][239]^=1
        with self.assertRaises(ValueError):
            Machine(binary(altered).decode()).proof(s)
        altered=json.loads(raw)
        altered['nodes'].append(['write',0,1])
        with self.assertRaises(ValueError):
            Machine(binary(altered).decode())
        with self.assertRaises(ValueError):
            Machine(raw+' ')

    def test_ols(self):
        self.assertEqual(ols([3,3,3],[1.,2.,3.]),[0.,2.])
        self.assertEqual(ols([0,1,2],[9.,6.,3.]),[-3.,9.])
        self.assertEqual(ceiling([0,0],[0,8],1.),.5)
        self.assertEqual(ceiling([1,2],[0,8],1.),1.)
        self.assertEqual(quality(np.full(1792,4.),np.full(1792,5.)),([672.,896.],1792,.875))

    def test_static(self):
        w=np.array(OPEN)
        y=signal([0,[],[]],w)[0]*(-1.)
        err,idx,ties=static(w,y)
        self.assertAlmostEqual(err,0.)
        self.assertEqual((idx,ties),(0,120))
        f=np.array([0,8,8,16,0])
        for g,limit in ((-.2,-.85),(1.5,1.15),(-1.,-1.)):
            loss,slope,offset=losses(f,f*g)
            self.assertAlmostEqual(slope[0],limit)
            self.assertAlmostEqual(loss[0],float(((slope[0]*f+offset[0]-g*f)**2).sum())+.35*offset[0]**2)

    def test_grades(self):
        t=dict(x=OPEN,y=[[0.]*6,[0.]*5+[40.]],ok=True)
        fee=dict(cpu=.5,kib=1234,wall=.5)
        a=dict(sha='x',cost=fee)
        z0=np.arange(1792)%40
        paid=np.asarray(t['y'],int)
        ref=dict(artifact=a['sha'],prefix=sha([OPEN,t['y']]),fee=fee,execution=fee,ok=True,
                 features=z0.astype('<i2').tobytes().hex(),head=[1.,0.],hits=1792,
                 q=1.,strata=[768.,1024.])
        def audit(**kw):
            return score(t,a,2,paid,z0,z0,ref|kw,Counter())[0]
        self.assertEqual(audit(),1.)
        for bad in [dict(prefix='z'),dict(head=[.999,0.]),dict(hits=1791),
                    dict(features=ref['features'][:-2]),dict(fee=fee|dict(cpu=4.6))]:
            with self.assertRaises(ValueError):
                audit(**bad)
        self.assertEqual(audit(fee=fee|dict(cpu=4.6),ok=False,q=0.),0.)


if __name__=='__main__':
    unittest.main()
