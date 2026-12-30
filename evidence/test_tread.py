import unittest
import numpy as np
from lab.tread import posterior_from_zero, panel, Belief, select
from lab.tread_trial import practice,job,snap
from lab.tread_verify import verify


class Mechanism(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank,cls.theta,cls.bill=practice(101)

    def test_basics(self):
        b=self.bank
        self.assertEqual(self.bill['learned_period'],4)
        self.assertEqual(len(b.ids),560)
        for i,g in enumerate(b.maps):
            self.assertEqual(b.null[i].sum(),16)
            self.assertEqual(len(b.w.table(g)),16)

    def test_forks(self):
        b=self.bank
        task=job(b,self.theta,101,98,'practice')
        other=job(b,self.theta,101,98,'practice',False)
        self.assertEqual(task['meta']['root'],other['meta']['root'])
        t=Belief(b)
        for k,(w,y) in enumerate(task['payload']['rows'],1):
            t.add(b.w.words.index(tuple(w)),y)
            self.assertEqual(snap(t),snap(posterior_from_zero(b,t.rows)))
            if k==8:
                p=panel(t)
                self.assertGreater(len(p['parents']),0)
                for m,ids in zip(p['maps'][len(t.ids):],p['parents'],strict=True):
                    self.assertEqual(len(b.w.table(m)),32)
                    for i in ids:
                        self.assertEqual(len(set(zip(m,b.maps[i]))),32)
            if k==16:
                self.assertEqual(select(t,self.theta)[0]['learned'],task['payload']['graphs']['learned'])
        r=verify(task['payload'])
        for k in ('16','32'):
            for arm in ('restored','batch'+k,'replay'+k):
                if k=='16' or arm=='restored':
                    self.assertEqual(r['learned'][k],r[arm][k])
                else:
                    self.assertEqual(r['batch32'][k],r['replay32'][k])
        self.assertNotEqual(task['payload']['graphs']['cut'],task['payload']['graphs']['learned'])

    def test_negative(self):
        b=self.bank
        t=Belief(b)
        t.add(0,1)
        with self.assertRaises(ValueError):t.add(0,0)
