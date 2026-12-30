import unittest
import numpy as np
from lab.signal_editor import signals,body,Bill,deploy,T,options
from lab.contrast_panel import run
from lab.signal_world import words
class Signals(unittest.TestCase):
    def test_both_directions(self):
        w=[(0,),(1,),(2,),(3,)]
        X=signals(w)
        c=[next(i for i,x in enumerate(X) if list(x)==v) for v in ([0,0,1,1],[0,1,0,1])]
        g=body(c,Bill())
        early=deploy(g,list(zip(w[::2],[1,1])))
        late=deploy(g,list(zip(w[::2],[1,1]))+list(zip(w,[0,1,1,0]))*2)
        self.assertEqual(run([early,late],w),[[1,0,1,0],[0,1,1,0]])

    def test_state_cap(self):
        w=sum(words(142,3)[:3],[])
        X=signals(w)
        for i,t in enumerate(T):
            for j,word in enumerate(w):
                x=0
                for u in word: x=t[x,u]
                self.assertEqual(X[i,j],x)
        cs,_,_=options(X,list(range(16)),list(range(2))*8)
        for c in cs: self.assertLessEqual(len(body(c,Bill())),8)
