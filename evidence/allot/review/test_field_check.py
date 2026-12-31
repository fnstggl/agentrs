"""Sentinels for receiver packets, repeated calls and aggregate display thresholds."""
import unittest

import numpy as np
import torch

if __package__:
    from . import recipient_check as u,service_check as s
else:
    import recipient_check as u,service_check as s

d=u.d


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d.ep_replay.configure()

    def test_mapping(self):
        v=[[3,0,-4,9,2,7,5,1],[1,0,-5,13,20,6,-7,-2]]
        h=[[0,2,7,3,6,5,1,4],[2,5,3,0,6,7,4,1]]
        mapped=u.bind(v,h)
        for old,new,permutation in zip(v,mapped,h):
            a=d.records.projections(old)
            b=d.records.projections(new)
            self.assertEqual(b,[a[sum(((j>>i)&1)<<idx for i,idx in enumerate(permutation))]
                                for j in range(256)])
        own=dict(rule=d.RULES[1],v=v)
        packets=u.packets(own,dict(rule=d.RULES[0],v=mapped))
        self.assertEqual(packets['restore'],own)
        self.assertEqual(packets['wrong']['v'][0],[-3,0,4,-9,-2,-7,-5,-1])
        self.assertEqual(packets['opposite'],dict(rule=d.RULES[0],v=v))
        self.assertEqual(set(packets['timing']),{'rule'})
        self.assertEqual(set(packets['weights']),{'v'})

    def test_repeated_and_refit(self):
        net=d.ep_replay.initial()
        x=d.records.schedule('blocks')[:8]
        y=[8.,10.5,18.,8.,10.5,13.,20.5,13.]
        a=d.source(x[:4],y[:4])
        b=d.source(x,y)
        _,raw=d.infer(net,a,3)
        self.assertEqual(len(raw),2*3*3*8)
        _,warm=d.infer(net,b,3,warm=raw)
        self.assertEqual(len(warm),2*7*3*8)
        # Incremental ridge must revise the target for an earlier sign.
        _,old=s.ridge(*a[1:],None)
        changed=b[2].clone()
        changed[:,1]=torch.arange(8).float()/28
        _,before=s.ridge(b[1],changed,old)
        _,after=s.ridge(b[1],changed,None)
        self.assertTrue(np.allclose(np.frombuffer(before,'<f8'),np.frombuffer(after,'<f8')))
        with self.assertRaises(ValueError):
            s.ridge(b[1],changed,bytes(len(old)))

    def test_rounded_threshold(self):
        for sign in (-1,1):
            score=d.grade('synthetic',[0,1]+64*[0,1],[8*sign,10.5*sign],
                          64*[8.8999*sign,11.4001*sign])
            self.assertEqual(score['hits'],64)
            self.assertEqual(score['head'],[8*sign,2.5*sign])


if __name__=='__main__':
    unittest.main()
