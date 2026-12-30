import unittest
import numpy as np
from lab.filter_editor import *
from lab.filter_host import *
from lab.filter_buyer import setup,opening,sequence,training
from lab.contrast_panel import run
from copy import deepcopy

class Filter(unittest.TestCase):
    def test_program(self):
        g=[2,0,1,0,0,0,0]
        group=np.eye(8,dtype=bool)
        group[0,2]=group[2,0]=True
        p=build(g,[0]*7,group,[1,0])
        xs=[(i,0,j,2,4,1,6) for i in range(8) for j in range(8)]
        self.assertEqual(run([p.dump()],xs)[0],[int(i!=0 or j not in (0,2)) for i,_,j,*t in xs])
    def test_replay(self):
        group=np.eye(8,dtype=bool)
        group[0,1]=group[1,0]=True
        prior=np.array([.7,.15,.15])
        b=setup(19,(0,)*7,group,prior)
        f=lambda x:int(x[2]==0 and x[3]<=1)
        opening(b,f)
        z=deepcopy(b)
        model={'w':[0]*18}
        q=sequence(b,f,model,'split')
        s=sequence(z,lambda x:1-f(x),model,'split')
        self.assertEqual(q[0],s[0])
        self.assertNotEqual(b.answers,z.answers)
    def test_blind(self):
        group=np.eye(8,dtype=bool)
        b=setup(65,(0,)*7,group,np.array([.5,.1,.4]))
        opening(b,lambda x:1)
        z=deepcopy(b)
        m={'w':[1]*18}
        for key in ('blind','batch'):
            x,y=deepcopy(b),deepcopy(z)
            self.assertEqual(sequence(x,lambda w:0,m,key),sequence(y,lambda w:1,m,key))
    def test_train(self):
        m=training(221,4)
        self.assertGreater(np.linalg.norm(m['w']),0)
        self.assertEqual(len(m['w']),18)
