"""Small physical examples. The tests do not use evaluation histories."""
import unittest
import numpy as np
if __package__:
    from .read_world import (BLOCK,OPEN,eligible,execute,head,lower,machine,profiles,
                             simulate,world)
    from .read_tape import compare_gauge,layout
    from .read_witness import hidden,isolate,joint,limits,middle
else:
    from read_world import BLOCK,OPEN,eligible,execute,head,lower,machine,profiles,simulate,world
    from read_tape import compare_gauge,layout
    from read_witness import hidden,isolate,joint,limits,middle


class Physical(unittest.TestCase):
    def test_middle(self):
        self.assertEqual(middle(),dict(checks=54,distinguished=12))
        self.assertEqual(isolate()['checks'],8208)

    def test_hidden(self):
        self.assertEqual([v[-1] for v in hidden()['values']],[8,9,24,24])
        self.assertEqual([v[1] for v in joint()],[7,7,7,8])
        self.assertEqual(limits()['heights'][-1],95)

    def test_edges(self):
        for k in ('Keep','Code','Slab','Relief','Keyed'):
            s,shift=world(433,k)
            words=OPEN+layout()
            y=execute(machine(lower(s)),s,words)+shift
            compare_gauge(dict(x=words,y=y.tolist()),s)
            t={'x':words,'y':y.tolist()}
            t['y'][3][0]+=1
            with self.assertRaises(ValueError):
                compare_gauge(t,s)

    def test_ties(self):
        x=np.array([[4,8,12,16,20,24]])
        self.assertEqual(head(x,[[5,9,13,15,19,23]]),(-1,[0,3,0,3,0]))
        self.assertEqual(head(x,[[30]*6]),(-2,[0]*5))
        fee=dict(cpu=2.5,kib=512*1024,wall=5.)
        self.assertTrue(eligible(fee,fee))
        self.assertFalse(eligible(fee,fee|dict(cpu=2.501)))
        self.assertFalse(eligible(fee|dict(kib=512*1024+1)))

    def test_decode(self):
        v=[2,[[0,1,2,5,4,3,0,0]]+[BLOCK]*10]
        vm=machine(lower(v))
        x=[[10,4],[11,4]]
        self.assertEqual(execute(vm,v,x).tolist(),[[5,7],[5,9]])
        for s in ([1,[BLOCK]*10],[2,[[1,1,2,5,5,5,0,0]]*11],
                  [3,[BLOCK]*11],[False,[]],[2,[[0,0,0,2,2,2,0,0]]*11]):
            with self.assertRaises(ValueError): profiles(s)
        for r in ([[-1]],[[120]],[[False]],[[4]*17]):
            with self.assertRaises(ValueError): simulate(v,r)
        a=lower(v)
        for field,b in (('charge',0),('bytes',1),('raw',a['raw']+' '),('sha','abc')):
            with self.assertRaises(ValueError): machine(a|{field:b})


if __name__=='__main__':
    unittest.main()
