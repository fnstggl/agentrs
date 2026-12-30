from lab.spool_probe import witness,synthesize
from lab.spool_study import learn,device,interact,trace
from lab.spool_followup import policy
from lab.spool import forecast
import unittest
class Probes(unittest.TestCase):
    def test_origin(self):
        a=((-2,-3,1,0),(0,0,-1,1))
        b=((-2,-3,1,0),(0,0,-1,0))
        self.assertEqual(witness(a,b),(0,3,2))
        self.assertIsNone(witness(a,a))
    def test_reproduction(self):
        p,_=learn(771)
        _,t,w=device(81001,'long')
        def reply(x):return trace(t,x)
        d=[(x,reply(x)) for x in w]
        u=interact(d,reply,p,990)
        v=policy(d,reply,p,990,'random')
        self.assertEqual(u['data'],v['data'])
        self.assertEqual(u['winner'],v['winner'])
        z=policy(d,reply,p,990,'target')
        for e in z['events']:
            ev=e['before']
            for j,i,k,w in ev['witnesses']:
                m=ev['candidates']
                self.assertNotEqual(forecast(m[i],w,[0,1,2]),forecast(m[k],w,[0,1,2]))
