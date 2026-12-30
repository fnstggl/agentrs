import unittest
import numpy as np
from lab.signal_split import score,mutate
from lab.signal_editor import deploy
from lab.contrast_panel import run
from lab.signal_world import words

class Surgery(unittest.TestCase):
    def test_histograms_against_vm(self):
        w=sum(words(982,4),[])
        g=[[1,0,0,1],[1,1,0,0]]
        gs=[g]+[z for z,_ in mutate(g)]
        rng=np.random.default_rng(301)
        y=rng.integers(2,size=(2,32))
        target=rng.integers(2,size=(2,len(w)-32))
        pred=score(gs,(w,y,target))
        actual=[]
        for cap in (16,32):
            for replies,z in zip(y,target):
                raw=[deploy(t,list(zip(w[:cap],replies[:cap].tolist()))) for t in gs]
                actual.append((np.array(run(raw,w[32:]))==z).mean(1))
        np.testing.assert_allclose(pred,np.mean(actual,0),atol=1.e-6)
