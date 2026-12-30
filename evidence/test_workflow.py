import unittest
from collections import Counter
from lab.workflow import *
from lab.worlds.workflow import catalog,device
from lab.workflow_pilot import practice
from test_stream_edit import trace
from lab.stream_crosscheck import count

class Workflow(unittest.TestCase):
    def setUp(self):
        self.p=Prior(memory(practice(927,66000)))
    def test_roles(self):
        x,y=catalog(927)
        self.assertTrue(set(x).isdisjoint(y))
        for i in range(4):
            self.assertEqual(sorted(a[i] for a in x),sorted(b[i] for b in y))
        self.assertEqual(sum(memory(practice(927,66000))),36)
        self.assertAlmostEqual(self.p.mass[UNSET],0)
    def test_paths(self):
        states=set()
        for k in ('keep','relabel','loop','branch'):
            b,t,w=device(70001,k,catalog(927)[0])
            first=[(x,trace(t,x)) for x in w]
            s=session(b,first,lambda x:trace(t,x),self.p,1)
            states.add(s['snapshot'])
            self.assertEqual(s['events'][0]['before'],s['snapshot'])
            self.assertEqual(len(s['data']),16)
            for n,e in enumerate(s['events']):
                self.assertEqual(e['prior'],digest(s['data'][:8+n]))
                if n:
                    self.assertEqual(e['before'],s['events'][n-1]['after'])
            z=constrained(calibrate(b,first),s['data'],self.p,Counter(),cap=10000)
            if z:
                self.assertEqual(count(z,s['data'],t)[2],0)
            if k in ('keep','relabel'):
                self.assertEqual(b['graph'],s['graph'])
        self.assertEqual(len(states),1)

    def test_recovery_and_cut(self):
        b,t,w=device(70002,'loop',catalog(927)[0])
        ask=lambda w: trace(t,w)
        d=[(x,ask(x)) for x in w]
        a=session(b,d,ask,self.p,2)
        v=session(b,d,ask,self.p,2,'cut')
        self.assertEqual(a['snapshot'],v['snapshot'])
        self.assertNotEqual(a['data'],v['data'])
        self.assertEqual(a['graph'],session(b,d,ask,self.p,2)['graph'])

if __name__=='__main__':
    unittest.main()
