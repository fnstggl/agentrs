import json
import unittest
from copy import deepcopy
from lab.meter_repair import collisions,revision,memory
from lab.meter_pilot import practice
from lab.meter import RAW,align,choose_code
from lab.meter_study import row,prep
from lab.meter_verify import audit
from lab.worlds.format_meter import instrument,setup

class MeterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p,u,_=prep(709)
        cls.r=json.loads(json.dumps(row(709,0,'lines',p,u)))

    def test_disagreement_and_export(self):
        z=audit(self.r,709,1,False)
        self.assertEqual(z['scores']['live'],z['scores']['restored'])

    def test_mutate_unused_prediction(self):
        from lab.meter_verify import digest
        r=deepcopy(self.r)
        e=r['agent']['events'][0]
        e['before']['alternatives']='bad'
        e['stamp']=digest(e['before'])
        with self.assertRaises(AssertionError):audit(r,709,1,False)

    def test_wrong_release(self):
        r=deepcopy(self.r)
        w,y=r['data'][15]
        y[-1]=(y[-1]+1)%4
        with self.assertRaises(AssertionError):audit(r,709,1,False)

    def test_cut_mutation(self):
        r=deepcopy(self.r)
        r['graphs']['cut']=r['graphs']['live']
        with self.assertRaises(ValueError):audit(r,709,1,False)

    def test_alignment(self):
        for h in (0,1,5):
            ts,n=memory(h)
            p,info=practice(h,'practice')
            self.assertEqual((ts[0],n,len(ts)),(p,info['optimum'],info['ties']))
            self.assertEqual(len(ts),1 if h==1 else 8)
            seed=66300000+100*h
            host=instrument(h,seed,'lines')
            d=[(w,host(w)) for w in setup(seed)]
            self.assertEqual(min((RAW,p),key=lambda t:collisions(d,t)),choose_code(d,p))

    def test_no_future(self):
        r=self.r
        opts,_=memory(709)
        d=r['data'][:16]
        g,log=revision(d[:8],iter(d[8:]),opts,r['seed'])
        self.assertEqual(g,r['graphs']['live'])
        altered=deepcopy(d)
        altered[-1][1][-1]^=1
        _,late=revision(altered[:8],iter(altered[8:]),opts,r['seed'])
        self.assertEqual(log[:-1],late[:-1])
