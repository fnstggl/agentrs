"""Independent finite challenges of the palette evaluator and transition menus."""
from collections import Counter
import copy
import unittest
import numpy as np
if __package__:
    from .read_sculpt import best_above,evaluate,expand,rebuild,same_trace,site_menu,spec
    from .read_world import signal
else:
    from read_sculpt import best_above,evaluate,expand,rebuild,same_trace,site_menu,spec
    from read_world import signal


class Checks(unittest.TestCase):
    def test_signed_colors(self):
        # Explicitly display every mask on queries, refit the polarity, then
        # score the long paths. Include reset and distance ties.
        rng=np.random.default_rng(2778)
        x=rng.integers(256,size=(16,4),dtype='i4')
        y=rng.integers(2,size=(16,4),dtype='i4')
        u=rng.integers(256,size=(10,12),dtype='i4')
        u[:2,:5]=[0,2,4,6,8]
        prices=rng.normal(size=120)
        trials=[[c,0,4,8,17,19,65,104,193]for c in (0,1,3,9,16)]
        scores,report=evaluate(x,y,u,prices,trials)
        for trial,score,rec in zip(trials,scores,report,strict=True):
            all_scores=[]
            for mask in range(128):
                layout=spec(expand(trial,mask))
                err=np.count_nonzero(signal(layout,x)[0]!=y)
                bits=signal(layout,u)[0].ravel()^int(err*2>x.size)
                all_scores.append(float((2*bits-1)@prices))
            self.assertAlmostEqual(score,max(all_scores))
            self.assertEqual(rec[0],best_above(-np.inf,all_scores))
        x[:]=0
        y[:8]=1
        y[8:]=0
        scores,report=evaluate(x,y,u,np.zeros_like(prices),trials)
        np.testing.assert_array_equal(scores,0)
        self.assertEqual(report.tolist(),[[0,0,128]]*5)

    def test_offer(self):
        points=[0,1,16,20,30,89,130,254]
        opts=site_menu(points,1,np.array([0,6,15,6,20,15]))
        self.assertEqual([next(iter(set(p)-set(points))) for p in opts],
                         [2,3,17,18,19,32,33,34,35,6,15])
        self.assertEqual(best_above(0.,[1.e-11,2.e-10,2.4e-10]),1)
        self.assertIsNone(best_above(1.,[1.,1.+1.e-12]))

    def test_flat_and_corrupted_trace(self):
        start=[0,16,0,2,4,6,8,10,12,14]+[0]*8
        x=[[0]*4]*16
        for free in (True,False):
            winner,q,t=rebuild(x,x,np.zeros(768),[start],free,Counter())
            self.assertEqual(winner,start)
            self.assertEqual(q,0.)
            self.assertEqual(t['attempts'],7*41)
            self.assertEqual(t['credit'],17*int(free))
            self.assertEqual(len(t['rows']),1)
            self.assertEqual(t['colors'],128*(1+287-t['rejected']+16*int(free)))
            damaged=copy.deepcopy(t)
            damaged['rows'][0][4]=15
            with self.assertRaises(ValueError):
                same_trace(t,damaged)


if __name__=='__main__':
    unittest.main()
